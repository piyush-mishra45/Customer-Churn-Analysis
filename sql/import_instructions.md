# SQL Setup and Data Import

The project works with **SQLite out of the box** (nothing to install) and with **MySQL 8** (database `customer_churn_db`).
All analysis queries live in `churn_analysis.sql` and use syntax common to both engines.

## Option A - SQLite (default, zero setup)

```bat
python main.py --step clean database
```
Creates `data\processed\customer_churn_db.sqlite`, loads the cleaned data, runs all queries and writes each result to
`outputs\sql_results\*.csv`. Open the `.sqlite` file in *DB Browser for SQLite* to explore it.

## Option B - MySQL 8

1. Install MySQL Server (https://dev.mysql.com/downloads/installer/) and note the root password.
2. Install the Python driver: `pip install pymysql`
3. Set credentials (Command Prompt):
   ```bat
   set MYSQL_HOST=localhost
   set MYSQL_USER=root
   set MYSQL_PASSWORD=your_password
   ```
4. Build everything from Python:
   ```bat
   python main.py --step clean database --db mysql
   ```
   This creates `customer_churn_db`, the `customer_churn` table (from `schema.sql`), inserts all rows and runs the queries.

### Manual import (without Python)

```bat
mysql -u root -p < sql\schema.sql
mysql -u root -p --local-infile=1 customer_churn_db
```
Then, inside the MySQL prompt (use forward slashes in the path):
```sql
SET GLOBAL local_infile = 1;
LOAD DATA LOCAL INFILE 'C:/Customer-Churn-Analysis/data/processed/telco_churn_clean.csv'
INTO TABLE customer_churn
FIELDS TERMINATED BY ',' ENCLOSED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 LINES;

SELECT COUNT(*) FROM customer_churn;   -- expect 7043
```
Alternatively use MySQL Workbench: *Server > Data Import*, or right-click the table > *Table Data Import Wizard* and pick the CSV.
Then run `sql\churn_analysis.sql` (it contains 15 queries; run them one at a time).

## Files

| File | Purpose |
|---|---|
| `schema.sql` | MySQL: creates `customer_churn_db` and the `customer_churn` table with indexes |
| `schema_sqlite.sql` | SQLite equivalent used by `src/database.py` |
| `churn_analysis.sql` | Queries Q01-Q14 (total/churned/retained customers, churn rate, churn by gender/contract/payment, average charges and tenure, highest-risk segments, retention, revenue, segmentation, churn trend) |
| *(insert script)* | Replaced by CSV import (above) and `src/database.py`, which bulk-inserts the cleaned CSV |

## Testing status

The queries and the SQLite path are executed and verified in the unit tests (results compared with pandas).
The MySQL path (`schema.sql`, `--db mysql`, `LOAD DATA`) could not be run in the build environment because no MySQL server
was available; it uses standard MySQL 8 syntax, but treat it as untested on your machine until you run it once.
