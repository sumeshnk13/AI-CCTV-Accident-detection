
# email_alert.py

import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

# CHANGE THESE DETAILS
SENDER_EMAIL = "harinimuniappan03@gmail.com"
APP_PASSWORD = "nvwh xpyc cycp xyeq"   # Gmail App Password
RECEIVER_EMAIL = "sumeshnk.in@gmail.com"


def send_email_alert(camera_id, grid_id, patrol_name):
    try:
        subject = "🚨 Accident Detected Alert"
        
        body = f"""
        Accident Detected!

        Camera ID : {camera_id}
        Grid ID   : {grid_id}
        Patrol    : {patrol_name}

        Time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

        Immediate action required!
        """

        msg = MIMEMultipart()
        msg["From"] = SENDER_EMAIL
        msg["To"] = RECEIVER_EMAIL
        msg["Subject"] = subject

        msg.attach(MIMEText(body, "plain"))

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, APP_PASSWORD)

        server.send_message(msg)
        server.quit()

        print("📧 Email alert sent successfully!")

    except Exception as e:
        print("Email sending failed:", e)