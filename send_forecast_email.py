#!/usr/bin/env python3
"""
FrontFinder AI — Automated Gmail SMTP Operational Forecast Emailer
==================================================================
Reads a completed 14-day 9-boundary GFS cycle manifest from `forecasts_global_v3/`,
renders a styled UTF-8 HTML + plain-text operational forecast summary (including
the Cloudflare web portal link and 9-class boundary count table at F000, F048,
F120, F168, F240, and F336), attaches the CONUS animated GIF loop, and sends it
directly via Gmail SMTP (SSL/465 or STARTTLS/587) using a Google App Password.

Configuration is loaded from `.gmail_smtp.env` (gitignored) and/or environment
variables:
    GMAIL_SMTP_USER=you@gmail.com
    GMAIL_SMTP_APP_PASSWORD=xxxx xxxx xxxx xxxx
    GMAIL_SMTP_TO=dave8506@gmail.com,david.drainer@us.af.mil
    GMAIL_SMTP_FROM_NAME=FrontFinder Forecast Bot
    GMAIL_SMTP_HOST=smtp.gmail.com
    GMAIL_SMTP_PORT=465
    FF_PORTAL_URL=https://frontfinder-portal.frontfinder-wx.workers.dev
"""

from __future__ import annotations

import argparse
import html
import json
import os
import smtplib
import ssl
import time
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path

SUMMARY_FHRS = [0, 48, 120, 168, 240, 336]
BOUNDARY_CLASSES = ["CF", "WF", "SF", "OF", "TROF", "DL", "TT", "ITCZ", "MT"]
DEFAULT_RECIPIENTS = "dave8506@gmail.com,david.drainer@us.af.mil"
DEFAULT_PORTAL_URL = "https://frontfinder-portal.frontfinder-wx.workers.dev"
MAX_ATTACHMENT_BYTES = 18 * 1024 * 1024  # ~24 MiB after base64; safely below Gmail's 25 MiB limit


def load_env_file(env_path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not env_path.is_file():
        return vals
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def get_config(key: str, env_vals: dict[str, str], default: str = "") -> str:
    val = os.environ.get(key)
    if val is not None and val.strip():
        return val.strip()
    return env_vals.get(key, default).strip()


def parse_recipients(raw: str) -> list[str]:
    return [addr.strip() for addr in raw.replace(";", ",").split(",") if addr.strip()]


def load_manifest(out_root: Path, cycle: str) -> tuple[dict, Path]:
    if cycle == "latest":
        manifest_path = out_root / "latest_manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"Not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cycle_tag = manifest["cycle_tag"]
        cycle_dir = out_root / f"gfs_{cycle_tag}"
        return manifest, cycle_dir

    cycle_tag = cycle
    cycle_dir = out_root / f"gfs_{cycle_tag}"
    manifest_path = cycle_dir / f"manifest_{cycle_tag}.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return manifest, cycle_dir


def resolve_attachment(cycle_dir: Path, attach_arg: str) -> Path | None:
    if not attach_arg or attach_arg.lower() == "none":
        return None
    candidate = Path(attach_arg)
    if candidate.is_file():
        return candidate
    for suffix in ("_v4_loop.gif", "_v3_loop.gif"):
        loop_path = cycle_dir / "loops" / f"{attach_arg}{suffix}"
        if loop_path.is_file():
            return loop_path
    raise SystemExit(f"Attachment not found: {attach_arg} (checked v4/v3 loops in {cycle_dir / 'loops'})")


def format_short_valid(valid_utc: str) -> str:
    # "2026-12-03T18:00:00Z" -> "12-03 18Z"
    if len(valid_utc) >= 13 and valid_utc[4] == "-" and valid_utc[10] == "T":
        return f"{valid_utc[5:10]} {valid_utc[11:13]}Z"
    return valid_utc


def format_models_summary(manifest: dict) -> str:
    models = manifest.get("models") or {}
    parts: list[str] = []
    m8 = models.get("model_8")
    if isinstance(m8, dict):
        m8_file = m8.get("file", "model_8")
        m8_backend = m8.get("backend", "tf").upper()
        parts.append(f"{m8_file} ({m8_backend})")
    m9 = models.get("model_9_trop")
    if isinstance(m9, dict):
        m9_file = m9.get("file", "model_9_trop")
        m9_prov = m9.get("provider", "ONNX")
        parts.append(f"{m9_file} ({m9_prov})")
    return " + ".join(parts) if parts else "model_8 + model_9_trop"


def build_summary_rows(manifest: dict) -> list[dict]:
    step_by_fhr = {
        int(step["fhr"]): step
        for step in manifest.get("steps") or []
        if "fhr" in step
    }
    rows: list[dict] = []
    for fhr in SUMMARY_FHRS:
        step = step_by_fhr.get(fhr)
        counts = (step or {}).get("boundary_counts") or {}
        valid_utc = (step or {}).get("valid_time_utc", "")
        rows.append({
            "fhr": fhr,
            "valid_utc": valid_utc,
            "counts": {cls: counts.get(cls) for cls in BOUNDARY_CLASSES},
        })
    return rows


def render_plain_text(
    manifest: dict,
    portal_url: str,
    rows: list[dict],
    attachment_path: Path | None,
) -> str:
    cycle_utc = manifest.get("cycle_utc", "unknown")
    cycle_tag = manifest.get("cycle_tag", "unknown")
    num_steps = manifest.get("num_steps", len(manifest.get("forecast_hours_completed") or []))
    runtime_sec = manifest.get("total_runtime_sec")
    peak_ram = manifest.get("peak_rss_mb")
    output_mb = manifest.get("total_output_mb")

    ver_label = "FrontFinder Global v4 (NOAA Symbology)" if manifest.get("version") == "v4" else "FrontFinder Global v3"
    lines = [
        f"{ver_label} — 9-Boundary GFS Forecast Summary ({cycle_utc})",
        "=" * 72,
        f"GFS Cycle (UTC):     {cycle_utc} (gfs_{cycle_tag})",
        f"Forecast Coverage:   {num_steps} steps (F000-F168 6-hourly + F180-F336 12-hourly)",
        f"Models:              {format_models_summary(manifest)}",
        f"Runtime / Peak RAM:  {runtime_sec:.1f}s | {peak_ram:.1f} MB RSS | {output_mb:.2f} MB local output"
        if isinstance(runtime_sec, (int, float))
        and isinstance(peak_ram, (int, float))
        and isinstance(output_mb, (int, float))
        else "Runtime / Peak RAM:  N/A",
        f"Cloudflare Portal:   {portal_url}",
        "",
        "9-Class Global Boundary Counts:",
        "Lead (Valid UTC)    |  CF |  WF |  SF |  OF | TROF | DL | TT | ITCZ | MT",
        "-" * 74,
    ]
    for row in rows:
        label = f"F{row['fhr']:03d} ({format_short_valid(row['valid_utc'])})" if row["valid_utc"] else f"F{row['fhr']:03d}"
        c = row["counts"]
        vals = [
            f"{c['CF']:>3}" if c["CF"] is not None else "  -",
            f"{c['WF']:>3}" if c["WF"] is not None else "  -",
            f"{c['SF']:>3}" if c["SF"] is not None else "  -",
            f"{c['OF']:>3}" if c["OF"] is not None else "  -",
            f"{c['TROF']:>4}" if c["TROF"] is not None else "   -",
            f"{c['DL']:>2}" if c["DL"] is not None else " -",
            f"{c['TT']:>2}" if c["TT"] is not None else " -",
            f"{c['ITCZ']:>4}" if c["ITCZ"] is not None else "   -",
            f"{c['MT']:>2}" if c["MT"] is not None else " -",
        ]
        lines.append(f"{label:<19} | " + " | ".join(vals))

    lines.append("")
    if attachment_path is not None:
        size_mb = attachment_path.stat().st_size / (1024 * 1024)
        lines.append(f"Attached: {attachment_path.name} ({size_mb:.2f} MB)")
    lines.append(
        "Full 7-domain animated loops (Global, CONUS, Americas, Europe, MidEast, Tropical, SH/Australia) "
        f"and GeoJSON overlays are available at {portal_url}."
    )
    return "\n".join(lines) + "\n"


def render_html(
    manifest: dict,
    portal_url: str,
    rows: list[dict],
    attachment_path: Path | None,
) -> str:
    cycle_utc = html.escape(str(manifest.get("cycle_utc", "unknown")))
    cycle_tag = html.escape(str(manifest.get("cycle_tag", "unknown")))
    num_steps = manifest.get("num_steps", len(manifest.get("forecast_hours_completed") or []))
    runtime_sec = manifest.get("total_runtime_sec")
    peak_ram = manifest.get("peak_rss_mb")
    output_mb = manifest.get("total_output_mb")
    portal_esc = html.escape(portal_url)
    models_esc = html.escape(format_models_summary(manifest))

    if (
        isinstance(runtime_sec, (int, float))
        and isinstance(peak_ram, (int, float))
        and isinstance(output_mb, (int, float))
    ):
        perf_text = f"{runtime_sec:.1f}s | Peak RSS: {peak_ram:.1f} MB | Local Output: {output_mb:.2f} MB"
    else:
        perf_text = "N/A"

    row_html_parts: list[str] = []
    for idx, row in enumerate(rows):
        bg = "#ffffff" if idx % 2 == 0 else "#f8fafc"
        valid_short = format_short_valid(row["valid_utc"])
        lead_label = f"F{row['fhr']:03d} ({valid_short})" if valid_short else f"F{row['fhr']:03d}"
        cells = [
            f'<td style="padding: 7px 10px; border: 1px solid #cbd5e1; text-align: left; font-weight: bold;">'
            f"{html.escape(lead_label)}</td>"
        ]
        for cls in BOUNDARY_CLASSES:
            val = row["counts"][cls]
            cell_txt = str(val) if val is not None else "&mdash;"
            cells.append(f'<td style="padding: 7px 6px; border: 1px solid #cbd5e1;">{cell_txt}</td>')
        row_html_parts.append(f'        <tr style="background-color: {bg};">\n          ' + "\n          ".join(cells) + "\n        </tr>")

    if attachment_path is not None:
        size_mb = attachment_path.stat().st_size / (1024 * 1024)
        attach_note = (
            f"Attached: <code>{html.escape(attachment_path.name)}</code> ({num_steps} frames, {size_mb:.2f} MB). "
        )
    else:
        attach_note = ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>FrontFinder GFS 9-Boundary Forecast - {cycle_utc}</title>
</head>
<body style="font-family: Arial, Helvetica, sans-serif; color: #1f2937; line-height: 1.5; margin: 0; padding: 20px; background-color: #f8fafc;">
  <div style="max-width: 780px; margin: 0 auto; background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 24px;">
    <h2 style="margin-top: 0; color: #0f172a; border-bottom: 2px solid #2563eb; padding-bottom: 8px;">
      FrontFinder Global v3 &mdash; 9-Boundary GFS Forecast Summary
    </h2>

    <p style="margin: 12px 0;">
      The latest 6-hourly 14-day global 9-boundary GFS forecast (with calibrated boundary probability shading and 7-domain animated GIF loops) has completed and been published to the remote Cloudflare portal.
    </p>

    <table style="width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 14px;">
      <tbody>
        <tr>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1; background-color: #f1f5f9; font-weight: bold; width: 32%;">GFS Cycle (UTC)</td>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1;">{cycle_utc} (<code>gfs_{cycle_tag}</code>)</td>
        </tr>
        <tr>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1; background-color: #f1f5f9; font-weight: bold;">Forecast Coverage</td>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1;">{num_steps} steps: F000&ndash;F168 (6-hourly) + F180&ndash;F336 (12-hourly)</td>
        </tr>
        <tr>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1; background-color: #f1f5f9; font-weight: bold;">Models</td>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1;">{models_esc}</td>
        </tr>
        <tr>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1; background-color: #f1f5f9; font-weight: bold;">Runtime / Peak RAM / Size</td>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1;">{html.escape(perf_text)}</td>
        </tr>
        <tr>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1; background-color: #f1f5f9; font-weight: bold;">Cloudflare Web Portal</td>
          <td style="padding: 8px 12px; border: 1px solid #cbd5e1;">
            <a href="{portal_esc}" style="color: #2563eb; text-decoration: none; font-weight: bold;">{portal_esc}</a>
          </td>
        </tr>
      </tbody>
    </table>

    <h3 style="color: #0f172a; margin: 20px 0 10px 0;">9-Class Global Boundary Counts</h3>
    <p style="font-size: 13px; color: #475569; margin: 0 0 10px 0;">
      Classes: Cold Front (CF), Warm Front (WF), Stationary Front (SF), Occluded Front (OF), Trough (TROF), Dryline (DL), Tropical Wave/Trough (TT), ITCZ, Monsoon Trough (MT).
    </p>

    <table style="width: 100%; border-collapse: collapse; font-size: 13px; text-align: center;">
      <thead>
        <tr style="background-color: #1e293b; color: #ffffff;">
          <th style="padding: 8px 10px; border: 1px solid #334155; text-align: left;">Lead / Valid UTC</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">CF</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">WF</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">SF</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">OF</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">TROF</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">DL</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">TT</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">ITCZ</th>
          <th style="padding: 8px 6px; border: 1px solid #334155;">MT</th>
        </tr>
      </thead>
      <tbody>
{chr(10).join(row_html_parts)}
      </tbody>
    </table>

    <p style="font-size: 13px; color: #475569; margin: 16px 0 0 0;">
      {attach_note}Full 7-domain animated loops (Global, CONUS, Americas, Europe, MidEast, Tropical, SH/Australia) and interactive GeoJSON overlays are available on the Cloudflare portal.
    </p>
  </div>
</body>
</html>
"""


def build_message(
    sender_email: str,
    sender_name: str,
    recipients: list[str],
    subject: str,
    plain_body: str,
    html_body: str,
    attachment_path: Path | None,
) -> EmailMessage:
    msg = EmailMessage()
    msg["From"] = formataddr((sender_name, sender_email)) if sender_name else sender_email
    msg["To"] = ", ".join(recipients)
    msg["Subject"] = subject
    msg.set_content(plain_body, charset="utf-8")
    msg.add_alternative(html_body, subtype="html", charset="utf-8")

    if attachment_path is not None:
        raw_bytes = attachment_path.read_bytes()
        if len(raw_bytes) > MAX_ATTACHMENT_BYTES:
            raise SystemExit(
                f"Attachment {attachment_path.name} is {len(raw_bytes) / (1024 * 1024):.2f} MB, "
                "which exceeds the safe 18 MB raw cap for Gmail's 25 MB MIME limit."
            )
        suffix = attachment_path.suffix.lower()
        if suffix == ".gif":
            maintype, subtype = "image", "gif"
        elif suffix == ".png":
            maintype, subtype = "image", "png"
        else:
            maintype, subtype = "application", "octet-stream"
        msg.add_attachment(
            raw_bytes,
            maintype=maintype,
            subtype=subtype,
            filename=attachment_path.name,
        )
    return msg


def send_via_smtp(
    msg: EmailMessage,
    host: str,
    port: int,
    username: str,
    app_password: str,
    timeout: int = 60,
    max_attempts: int = 3,
) -> None:
    context = ssl.create_default_context()
    last_err: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            if port == 465:
                with smtplib.SMTP_SSL(host, port, timeout=timeout, context=context) as server:
                    server.login(username, app_password)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(host, port, timeout=timeout) as server:
                    server.ehlo()
                    server.starttls(context=context)
                    server.ehlo()
                    server.login(username, app_password)
                    server.send_message(msg)
            return
        except smtplib.SMTPAuthenticationError as exc:
            raise SystemExit(
                f"Gmail SMTP authentication failed for {username}: {exc}. "
                "Verify GMAIL_SMTP_USER and GMAIL_SMTP_APP_PASSWORD (16-char Google App Password) "
                "in .gmail_smtp.env."
            ) from exc
        except (smtplib.SMTPException, OSError) as exc:
            last_err = exc
            if attempt < max_attempts:
                wait_s = 2 ** attempt
                print(
                    f"  [retry {attempt}/{max_attempts}] Transient SMTP error ({exc}); retrying in {wait_s}s...",
                    flush=True,
                )
                time.sleep(wait_s)

    raise SystemExit(f"Failed to send email after {max_attempts} attempts: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Send FrontFinder Global v3 operational forecast email via Gmail SMTP"
    )
    parser.add_argument("--cycle", type=str, default="latest", help="YYYYMMDDHH or 'latest'")
    parser.add_argument("--out_root", type=str, default="forecasts_global_v3")
    parser.add_argument("--to", type=str, default="", help="Comma-separated recipient list (overrides GMAIL_SMTP_TO)")
    parser.add_argument(
        "--attach",
        type=str,
        default="conus",
        help="Loop domain name (e.g. 'conus'), explicit file path, or 'none'",
    )
    parser.add_argument("--portal_url", type=str, default="", help="Override Cloudflare portal URL")
    parser.add_argument("--timeout", type=int, default=60, help="SMTP socket timeout in seconds")
    parser.add_argument("--save_html", type=str, default="", help="Optional path to save the rendered HTML email body")
    parser.add_argument("--dry_run", action="store_true", help="Build message and print summary without sending")
    args = parser.parse_args()

    t0 = time.time()
    repo_root = Path(__file__).resolve().parent
    smtp_env = load_env_file(repo_root / ".gmail_smtp.env")
    cf_env = load_env_file(repo_root / ".cloudflare_portal.env")

    portal_url = (
        args.portal_url.strip()
        or get_config("FF_PORTAL_URL", smtp_env)
        or get_config("FF_PORTAL_URL", cf_env)
        or DEFAULT_PORTAL_URL
    )
    smtp_host = get_config("GMAIL_SMTP_HOST", smtp_env, "smtp.gmail.com")
    smtp_port = int(get_config("GMAIL_SMTP_PORT", smtp_env, "465"))
    smtp_user = get_config("GMAIL_SMTP_USER", smtp_env)
    smtp_pass = get_config("GMAIL_SMTP_APP_PASSWORD", smtp_env).replace(" ", "")
    sender_name = get_config("GMAIL_SMTP_FROM_NAME", smtp_env, "FrontFinder Forecast Bot")
    raw_to = args.to.strip() or get_config("GMAIL_SMTP_TO", smtp_env, DEFAULT_RECIPIENTS)
    recipients = parse_recipients(raw_to)

    if not recipients:
        raise SystemExit("No recipients specified via --to or GMAIL_SMTP_TO.")

    out_root = repo_root / args.out_root
    manifest, cycle_dir = load_manifest(out_root, args.cycle)
    cycle_utc = manifest.get("cycle_utc", "unknown")
    cycle_tag = manifest.get("cycle_tag", args.cycle)
    attachment_path = resolve_attachment(cycle_dir, args.attach)

    subject = f"FrontFinder GFS 9-Boundary Forecast - {cycle_utc}"
    rows = build_summary_rows(manifest)
    plain_body = render_plain_text(manifest, portal_url, rows, attachment_path)
    html_body = render_html(manifest, portal_url, rows, attachment_path)

    if args.save_html:
        out_html = Path(args.save_html)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(html_body, encoding="utf-8")

    sender_display = smtp_user or "dry-run@gmail.com"
    msg = build_message(
        sender_email=sender_display,
        sender_name=sender_name,
        recipients=recipients,
        subject=subject,
        plain_body=plain_body,
        html_body=html_body,
        attachment_path=attachment_path,
    )
    mime_mb = len(msg.as_bytes()) / (1024 * 1024)
    attach_desc = (
        f"{attachment_path.name} ({attachment_path.stat().st_size / (1024 * 1024):.2f} MB)"
        if attachment_path is not None
        else "none"
    )

    if args.dry_run:
        print(
            f"=== DRY RUN | Cycle {cycle_tag} ({cycle_utc}) ===\n"
            f"  SMTP:       {smtp_host}:{smtp_port} (user={'configured' if smtp_user else 'MISSING'})\n"
            f"  To:         {', '.join(recipients)}\n"
            f"  Subject:    {subject}\n"
            f"  Portal:     {portal_url}\n"
            f"  Attachment: {attach_desc}\n"
            f"  MIME Size:  {mime_mb:.2f} MB",
            flush=True,
        )
        return

    if not smtp_user or not smtp_pass:
        raise SystemExit(
            "Missing GMAIL_SMTP_USER or GMAIL_SMTP_APP_PASSWORD in environment or "
            f"{repo_root / '.gmail_smtp.env'}. Copy .gmail_smtp.env.example to .gmail_smtp.env "
            "and set your 16-character Google App Password."
        )

    print(
        f"=== Sending FrontFinder Email | Cycle {cycle_tag} ({cycle_utc}) -> {', '.join(recipients)} ===",
        flush=True,
    )
    send_via_smtp(
        msg=msg,
        host=smtp_host,
        port=smtp_port,
        username=smtp_user,
        app_password=smtp_pass,
        timeout=args.timeout,
    )
    print(
        f"=== Email Sent! Cycle {cycle_tag} | {len(recipients)} recipient(s) | "
        f"Attachment: {attach_desc} | MIME: {mime_mb:.2f} MB | {time.time() - t0:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
