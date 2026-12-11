import sqlite3, sys

db, path = 'data/raw_db/maleg_raw.db', sys.argv[1]
con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
for stmt in open(path).read().split(';'):
    if not stmt.strip():
        continue
    cur = con.execute(stmt)
    print('>>', ' '.join(stmt.split())[:80])
    print([d[0] for d in cur.description])
    for row in cur.fetchall():
        print(row)
    print()
