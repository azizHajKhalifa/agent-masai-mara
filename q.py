"""
q.py — run a SQL query against mara.duckdb.

"""
import sys
import duckdb

con = duckdb.connect("mara.duckdb", read_only=True)
con.sql(sys.argv[1]).show()