import sys
import os
import firebase_admin
from firebase_admin import credentials, storage

cred = credentials.Certificate("firebase_key.json")
firebase_admin.initialize_app(cred, {
    'storageBucket': 'driver-downside-prototype2.firebasestorage.app'
})

bucket = storage.bucket()

def upload(file_path):
    blob = bucket.blob(f"alerts/{os.path.basename(file_path)}")
    blob.upload_from_filename(file_path)
    blob.make_public()
    print("\n🌍 UPLOAD SUCCESS")
    print("Public URL:", blob.public_url)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python upload.py <file_path>")
        sys.exit(1)

    upload(sys.argv[1])

