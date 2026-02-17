# download.py
import gdown
import re
from pathlib import Path

def gdrive_id_from_url(url):
    # handles common Google Drive share URL forms
    m = re.search(r'/d/([a-zA-Z0-9_-]+)', url)
    if m: return m.group(1)
    m = re.search(r'id=([a-zA-Z0-9_-]+)', url)
    if m: return m.group(1)
    raise ValueError("Can't extract file id from url")

def download_gdrive(url, dest):
    file_id = gdrive_id_from_url(url)
    gdown.download(f"https://drive.google.com/uc?id={file_id}", str(dest), quiet=False)

# usage
download_gdrive("https://drive.google.com/file/d/1u-9jqCb8SJRAyVpiBXIgtD5FzWRHit9o/view?usp=sharing", "data.zip")
