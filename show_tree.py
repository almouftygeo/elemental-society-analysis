import os

def show_tree(path=".", prefix="", depth=0, max_depth=2):
    if depth > max_depth:
        return
    entries = sorted(os.listdir(path))
    entries = [e for e in entries if not e.startswith('.') and e != '__pycache__']
    for i, entry in enumerate(entries):
        full = os.path.join(path, entry)
        connector = "|-- " if i < len(entries) - 1 else "`-- "
        print(prefix + connector + entry)
        if os.path.isdir(full):
            extension = "|   " if i < len(entries) - 1 else "    "
            show_tree(full, prefix + extension, depth + 1, max_depth)

if __name__ == "__main__":
    print(".")
    show_tree()
