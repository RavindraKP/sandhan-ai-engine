import os
import shutil

def clean():
    # Paths to clean
    targets = [
        "data/processed",
        "best_model.pth",
        "deployment_config.yaml"
    ]
    
    print("🧹 Cleaning Project Artifacts...")
    for t in targets:
        if os.path.exists(t):
            if os.path.isdir(t):
                shutil.rmtree(t)
                os.makedirs(t) # Recreate empty dir
                print(f"   - Reset directory: {t}")
            else:
                os.remove(t)
                print(f"   - Removed file: {t}")
        else:
            if "processed" in t: os.makedirs(t)

    print("✨ Clean complete. Ready for setup.")

if __name__ == "__main__":
    clean()