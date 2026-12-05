from utils.drive_api import list_folder

files = list_folder()

print("Google Drive API connected successfully!")
print("\nProject contents:")

for file in files:
    print("-", file["name"])