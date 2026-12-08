"""Fictional sample dataset in schema ``sample`` and the read-only role the SQL tools use.

Every name, email and number below is generated; none of it describes real people or companies.
Emails use the reserved ``example.com`` domain.

The role name and password come from READONLY_DATABASE_URL. The role can connect, use schema
``sample`` and SELECT from its tables; nothing else is granted. Its sessions default to read-only
transactions with a statement timeout, on top of the checks the tool itself applies.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-08
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.engine import make_url

from agent_runner.config import get_settings

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

FICTIONAL = "Fictional sample data generated for agent-runner demos; not real people or companies."

SCHEMA_SQL = f"""
CREATE SCHEMA sample;
COMMENT ON SCHEMA sample IS '{FICTIONAL}';

CREATE TABLE sample.customers (
    id integer PRIMARY KEY,
    name text NOT NULL,
    email text NOT NULL,
    country text NOT NULL,
    signup_date date NOT NULL
);
COMMENT ON TABLE sample.customers IS 'Customers of a made-up outdoor-gear shop. {FICTIONAL}';

CREATE TABLE sample.products (
    id integer PRIMARY KEY,
    name text NOT NULL,
    category text NOT NULL,
    unit_price numeric(10, 2) NOT NULL
);
COMMENT ON TABLE sample.products IS 'Product catalogue. {FICTIONAL}';

CREATE TABLE sample.orders (
    id integer PRIMARY KEY,
    customer_id integer NOT NULL REFERENCES sample.customers (id),
    order_date date NOT NULL,
    status text NOT NULL
);
COMMENT ON TABLE sample.orders IS 'Orders placed during 2025. {FICTIONAL}';

CREATE TABLE sample.order_items (
    id integer PRIMARY KEY,
    order_id integer NOT NULL REFERENCES sample.orders (id),
    product_id integer NOT NULL REFERENCES sample.products (id),
    quantity integer NOT NULL,
    unit_price numeric(10, 2) NOT NULL
);
COMMENT ON TABLE sample.order_items IS 'Order lines; unit_price is the price paid. {FICTIONAL}';
"""

DATA_SQL = """
INSERT INTO sample.products (id, name, category, unit_price) VALUES
    (1, 'Ridgeline 2P Tent', 'Camping', 289.00),
    (2, 'Ember Camp Stove', 'Camping', 74.50),
    (3, 'Drift Sleeping Bag -5C', 'Camping', 159.00),
    (4, 'Lumen Headlamp', 'Camping', 34.99),
    (5, 'Basin Water Filter', 'Camping', 44.00),
    (6, 'Cairn Trekking Poles', 'Hiking', 89.00),
    (7, 'Switchback 38L Pack', 'Hiking', 139.00),
    (8, 'Tarn Daypack 20L', 'Hiking', 69.00),
    (9, 'Scree Gaiters', 'Hiking', 39.50),
    (10, 'Granite Harness', 'Climbing', 64.00),
    (11, 'Crux Climbing Shoes', 'Climbing', 119.00),
    (12, 'Belay Device Kit', 'Climbing', 42.00),
    (13, 'Dynamic Rope 60m', 'Climbing', 189.00),
    (14, 'Chalk Bag', 'Climbing', 19.00),
    (15, 'Stormshell Jacket', 'Apparel', 229.00),
    (16, 'Thermal Base Layer', 'Apparel', 58.00),
    (17, 'Fleece Midlayer', 'Apparel', 79.00),
    (18, 'Trail Shorts', 'Apparel', 45.00),
    (19, 'Wool Hiking Socks', 'Apparel', 18.50),
    (20, 'Summit Down Vest', 'Apparel', 149.00),
    (21, 'Trailrunner Shoes', 'Footwear', 135.00),
    (22, 'Alpine Boots', 'Footwear', 249.00),
    (23, 'Camp Sandals', 'Footwear', 49.00),
    (24, 'Approach Shoes', 'Footwear', 159.00);

INSERT INTO sample.customers (id, name, email, country, signup_date)
SELECT
    i,
    first_name || ' ' || last_name,
    lower(first_name || '.' || last_name || i) || '@example.com',
    (ARRAY['Australia', 'New Zealand', 'Canada', 'Germany', 'Japan', 'United Kingdom'])[1 + i % 6],
    DATE '2023-01-01' + (i * 17) % 700
FROM generate_series(1, 60) AS i,
LATERAL (
    SELECT
        (ARRAY['Avery', 'Blake', 'Casey', 'Devon', 'Emery', 'Finley', 'Harper', 'Jordan',
               'Kai', 'Logan', 'Morgan', 'Quinn'])[1 + i % 12] AS first_name,
        (ARRAY['Ashdown', 'Brightwater', 'Coldridge', 'Dunmore', 'Ellery', 'Fairholm',
               'Greystone', 'Hollins', 'Ivers', 'Jessop'])[1 + (i * 7) % 10] AS last_name
) AS names;

INSERT INTO sample.orders (id, customer_id, order_date, status)
SELECT
    i,
    1 + (i * 37) % 60,
    DATE '2025-01-01' + (i * 13) % 365,
    (ARRAY['delivered', 'delivered', 'delivered', 'delivered', 'delivered', 'delivered',
           'shipped', 'shipped', 'cancelled', 'returned'])[1 + i % 10]
FROM generate_series(1, 400) AS i;

INSERT INTO sample.order_items (id, order_id, product_id, quantity, unit_price)
SELECT
    row_number() OVER (ORDER BY o.id, line),
    o.id,
    p.id,
    1 + (o.id + line) % 4,
    p.unit_price
FROM sample.orders AS o
CROSS JOIN LATERAL generate_series(1, 1 + o.id % 3) AS line
JOIN sample.products AS p ON p.id = 1 + (o.id * 7 + line * 11) % 24;
"""


def upgrade() -> None:
    op.execute(SCHEMA_SQL)
    op.execute(DATA_SQL)

    url = make_url(get_settings().readonly_database_url)
    role, password = url.username, url.password
    if not role or not password:
        raise RuntimeError("READONLY_DATABASE_URL must include a username and password")

    bind = op.get_bind()

    def quoted(template: str, *args: str) -> str:
        # Let PostgreSQL quote identifiers (%I) and literals (%L).
        params = {f"a{i}": arg for i, arg in enumerate(args)}
        placeholders = ", ".join(f"CAST(:a{i} AS text)" for i in range(len(args)))
        statement = bind.execute(
            sa.text(f"SELECT format('{template}', {placeholders})"), params
        ).scalar_one()
        return str(statement)

    def run_raw(statement: str) -> None:
        # Sent to the driver untouched (no parameter processing): the text is already quoted
        # by format(), and a password may contain characters such as % or :.
        cursor = bind.connection.cursor()
        try:
            cursor.execute(statement)
        finally:
            cursor.close()

    exists = bind.execute(
        sa.text("SELECT 1 FROM pg_roles WHERE rolname = :role"), {"role": role}
    ).first()
    if exists is None:
        run_raw(quoted("CREATE ROLE %I", role))
    database = bind.execute(sa.text("SELECT current_database()")).scalar_one()
    for template, args in (
        (
            "ALTER ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT "
            "NOREPLICATION NOBYPASSRLS CONNECTION LIMIT 20 PASSWORD %L",
            (role, password),
        ),
        ("ALTER ROLE %I SET default_transaction_read_only = on", (role,)),
        ("ALTER ROLE %I SET statement_timeout = ''10s''", (role,)),
        ("ALTER ROLE %I SET search_path = sample", (role,)),
        ("GRANT CONNECT ON DATABASE %I TO %I", (str(database), role)),
        ("GRANT USAGE ON SCHEMA sample TO %I", (role,)),
        ("GRANT SELECT ON ALL TABLES IN SCHEMA sample TO %I", (role,)),
    ):
        run_raw(quoted(template, *args))


def downgrade() -> None:
    role = make_url(get_settings().readonly_database_url).username
    op.execute("DROP SCHEMA sample CASCADE")
    if role:
        bind = op.get_bind()
        statement = bind.execute(
            sa.text(
                "SELECT format('REVOKE CONNECT ON DATABASE %I FROM %I', current_database(), CAST(:r AS text))"
            ),
            {"r": role},
        ).scalar_one()
        bind.exec_driver_sql(str(statement))
