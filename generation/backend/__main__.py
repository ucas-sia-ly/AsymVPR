"""Start the optional GPU service only with explicit --execute."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print('Plan only: external LightX2V/Qwen backend, BF16 Lightning 4 steps. Add --execute to load GPU models.')
        return
    import os
    import uvicorn
    from .server import app
    uvicorn.run(app, host='127.0.0.1', port=int(os.getenv('LIGHTX2V_PORT', '8001')))


if __name__ == '__main__':
    main()
