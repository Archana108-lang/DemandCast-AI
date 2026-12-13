import sqlite3,json
from pathlib import Path
DB=Path(__file__).resolve().parent/'data/history.db'
def connect():
    c=sqlite3.connect(DB);c.execute('CREATE TABLE IF NOT EXISTS forecasts(id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, sku TEXT, dc TEXT, payload TEXT)');return c
def save(sku,dc,payload):
    with connect() as c: return c.execute('INSERT INTO forecasts(sku,dc,payload) VALUES(?,?,?)',(sku,dc,json.dumps(payload))).lastrowid
def history():
    with connect() as c: return [dict(id=r[0],created=r[1],sku=r[2],dc=r[3],payload=json.loads(r[4])) for r in c.execute('SELECT * FROM forecasts ORDER BY id DESC LIMIT 100')]
def delete(id=None):
    with connect() as c:
        return c.execute('DELETE FROM forecasts' if id is None else 'DELETE FROM forecasts WHERE id=?',() if id is None else (id,)).rowcount
