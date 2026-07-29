"""Reconciliation SQL constants.

Ported verbatim from v01 `data/pgsql_queries.py`, with placeholders converted
from psycopg2 ``%s`` style to asyncpg positional ``$1`` style. The queries
themselves are unchanged.
"""

from __future__ import annotations

from typing import Final

TOTAL_AMOUNT: Final[str] = """
SELECT SUM("chargeamount")
FROM invoiceline
WHERE "invoiceid" = $1;
"""

MISSING_PARCELS: Final[str] = """
SELECT
    vil.invoicenumber,
    COUNT(*) AS missing_count
FROM vendorinvoiceline vil
LEFT JOIN invoiceline il
    ON vil.trackingnumber = il.trackingnumber
    AND vil.invoicenumber = il.invoiceid
WHERE vil.invoicenumber = $1
AND il.trackingnumber IS NULL
GROUP BY vil.invoicenumber;
"""

DUPLICATE_PARCELS: Final[str] = """
SELECT
    il.invoiceid,
    il.invoicelinestatus,
    il.invoicelinestatusmsg,
    il.chargetype,
    COUNT(*) AS duplicate_count
FROM invoiceline il
JOIN vendorinvoiceline vil
    ON vil.trackingnumber = il.trackingnumber
    AND vil.invoicenumber = il.invoiceid
    AND vil.chargetype = il.chargetype
WHERE vil.invoicenumber = $1
GROUP BY
    il.invoiceid,
    il.invoicelinestatus,
    il.invoicelinestatusmsg,
    il.chargetype,
    il.trackingnumber
HAVING COUNT(*) > 1;
"""

MISMATCHED_PARCELS: Final[str] = """
SELECT
    il.invoiceid,
    il.invoicelinestatus,
    il.invoicelinestatusmsg,
    COUNT(*) AS count_lines
FROM vendorinvoiceline vil
JOIN invoiceline il
    ON vil.trackingnumber = il.trackingnumber
    AND vil.invoicenumber = il.invoiceid
    AND vil.chargetype = il.chargetype
WHERE vil.invoicenumber = $1
GROUP BY
    il.invoiceid,
    il.invoicelinestatus,
    il.invoicelinestatusmsg;
"""

FAILED_PARCELS: Final[str] = """
SELECT
    il.invoiceid,
    il.invoicelinestatusmsg,
    COUNT(*) AS failed_count
FROM invoiceline il
JOIN vendorinvoiceline vil
    ON vil.trackingnumber = il.trackingnumber
    AND vil.invoicenumber = il.invoiceid
    AND vil.chargetype = il.chargetype
WHERE vil.invoicenumber = $1
AND il.invoicelinestatus = 'REJECTED'
GROUP BY il.invoiceid, il.invoicelinestatusmsg;
"""
