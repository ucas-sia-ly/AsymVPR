"""CPU inspection by default; generation requires --execute."""
import sys

if __name__ == "__main__":
    if sys.argv[1:2] == ['plan']:
        from .planning import main
        main(sys.argv[2:])
    else:
        from .night import main
        main()
