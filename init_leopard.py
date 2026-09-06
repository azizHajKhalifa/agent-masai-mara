""" leopard had no description (NULL), so it never
went through enrichment. This gives it a rough starting description so
improve_descriptions.py has something to improve upon, same as every
other species originally had."""

import duckdb

con = duckdb.connect("mara.duckdb")
con.execute("""
    UPDATE categories
    SET description = 'Spotted wild cat.',
        kind = 'wild_mammal',
        iucn_status = 'VU'
    WHERE name = 'leopard'
""")
con.close()
print("leopard initialized")