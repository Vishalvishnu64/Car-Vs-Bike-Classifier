import sys
import os

def main():
    print("=" * 60)
    print(" CAR vs BIKE Image Classification Application Launcher ")
    print("=" * 60)

    # 1. Verify Python & imports
    try:
        import torch
        import torchvision
        import sklearn
        import PIL
        import flask
        print(f"[+] PyTorch {torch.__version__} loaded.")
        print(f"[+] Device: {'CUDA (GPU)' if torch.cuda.is_available() else 'CPU'}")
    except ImportError as e:
        print(f"[-] Missing dependency: {e}")
        print("[!] Please run: pip install -r requirements.txt")
        sys.exit(1)

    # 2. Verify dataset directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    bike_dir = os.path.join(base_dir, 'Bike')
    car_dir = os.path.join(base_dir, 'Car')

    if not os.path.exists(bike_dir) or not os.path.exists(car_dir):
        print(f"[-] Warning: Expected 'Bike' and 'Car' folders at {base_dir}")

    # 3. Start web app
    from app import app
    print("\n[+] Starting Web Application Dashboard...")
    print("[+] Dashboard URL: http://127.0.0.1:5000\n")
    app.run(host='127.0.0.1', port=5000, debug=False)

if __name__ == '__main__':
    main()
