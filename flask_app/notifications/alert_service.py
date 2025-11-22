import smtplib
from email.mime.text import MIMEText
from twilio.rest import Client
import config


def send_email_alert(leak_percent):
    """Send an email alert when oil leak is detected."""
    msg = MIMEText(
        f"⚠️ ALERT: Oil leak detected ({leak_percent:.2f}%). Immediate action required."
    )
    msg["Subject"] = "Oil Leak Detection Alert"
    msg["From"] = config.EMAIL_SENDER
    msg["To"] = config.EMAIL_RECEIVER

    try:
        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(config.EMAIL_SENDER, config.EMAIL_PASSWORD)
            server.sendmail(
                config.EMAIL_SENDER, config.EMAIL_RECEIVER, msg.as_string()
            )
        print("✅ Email alert sent successfully!")
    except Exception as e:
        print("❌ Email alert failed:", e)


def send_sms_alert(leak_percent):
    """Send SMS alert using Twilio API."""
    try:
        client = Client(config.TWILIO_SID, config.TWILIO_AUTH)
        message = client.messages.create(
            body=f"⚠️ Oil leak detected ({leak_percent:.2f}%). Please check immediately.",
            from_=config.TWILIO_FROM,
            to=config.TWILIO_TO,
        )
        print(f"📩 SMS sent successfully! SID: {message.sid}")
    except Exception as e:
        print("❌ SMS alert failed:", e)
