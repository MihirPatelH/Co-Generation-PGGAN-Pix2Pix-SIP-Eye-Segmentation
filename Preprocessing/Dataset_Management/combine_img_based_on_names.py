import os
import shutil

# ==============================================================================
# --- CONFIGURATION ---
# ==============================================================================

# The folder where you want to have ALL images (The Destination)
MAIN_FOLDER = r"path/to/main/folder"

# The backup folder to copy from if an image is missing in Main (The Source)
SECONDARY_FOLDER = r"path/to/secondary/folder"

# The range of image names (e.g., 1.png to 707.png)
START_NUM = 1
END_NUM = 707

# File extension (Assuming .png based on your previous work)
EXTENSION = ".png"


# ==============================================================================
# --- EXECUTION ---
# ==============================================================================

def fill_missing_files():
    copied_count = 0
    missing_everywhere = []

    print(f"Checking images {START_NUM} to {END_NUM}...")
    print(f"Main: {MAIN_FOLDER}")
    print(f"Secondary: {SECONDARY_FOLDER}")
    print("-" * 30)

    for i in range(START_NUM, END_NUM + 1):
        filename = f"{i}{EXTENSION}"

        main_path = os.path.join(MAIN_FOLDER, filename)
        secondary_path = os.path.join(SECONDARY_FOLDER, filename)

        # 1. Check if file exists in MAIN folder
        if not os.path.exists(main_path):
            # It's missing! Check if it exists in SECONDARY folder
            if os.path.exists(secondary_path):
                try:
                    # Copy the file
                    shutil.copy2(secondary_path, main_path)
                    print(f"✅ Restored missing file: {filename}")
                    copied_count += 1
                except Exception as e:
                    print(f"❌ Error copying {filename}: {e}")
            else:
                # Missing in BOTH folders
                missing_everywhere.append(filename)
                # print(f"⚠️ Missing everywhere: {filename}") # Uncomment if you want to see every missing file

    print("-" * 30)
    print(f"✨ Process Complete!")
    print(f"📥 Total files restored from Secondary: {copied_count}")

    if missing_everywhere:
        print(f"⚠️ Total files still missing (not found in either folder): {len(missing_everywhere)}")
        # print(f"Missing Files: {missing_everywhere}")


if __name__ == "__main__":
    fill_missing_files()