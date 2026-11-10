import os
import sys
import json
import time
import sqlite3
import hashlib
import datetime
from fastapi import FastAPI, Request, HTTPException
import uvicorn

# OrderFlow Legacy B2B Order & Inventory System (v1.0 - Unmanaged Monolith)
# WARNING: Do not touch process_order logic without manual QA sign-off!

app = FastAPI(title="OrderFlow Legacy Monolith", version="1.0.0")

DB_PATH = "orderflow_prod.db"
ADMIN_SECRET_TOKEN = "of_prod_secret_99481_admin_key"
AUDIT_LOG_FILE = "audit_events.log"


def init_legacy_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "CREATE TABLE IF NOT EXISTS products ("
        "sku TEXT PRIMARY KEY, name TEXT, category TEXT, "
        "unit_price REAL, stock INTEGER, reorder_level INTEGER)"
    )
    c.execute(
        "CREATE TABLE IF NOT EXISTS customers ("
        "customer_id TEXT PRIMARY KEY, name TEXT, tier TEXT, "
        "region TEXT, credit_limit REAL, current_balance REAL, active INTEGER)"
    )
    c.execute(
        "CREATE TABLE IF NOT EXISTS orders ("
        "order_id TEXT PRIMARY KEY, customer_id TEXT, items_json TEXT, "
        "subtotal REAL, discount REAL, tax REAL, shipping REAL, total REAL, "
        "status TEXT, checksum TEXT, created_at TEXT)"
    )
    # Seed default data if empty
    c.execute("SELECT COUNT(*) FROM products")
    if c.fetchone()[0] == 0:
        c.executemany(
            "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("SKU-100", "Industrial Sensor Pro", "hardware", 250.0, 120, 20),
                ("SKU-200", "Edge Gateway Controller", "hardware", 800.0, 45, 10),
                ("SKU-300", "Telemetry License Annual", "software", 1200.0, 999, 0),
                ("SKU-400", "RS485 Shielded Cable 10m", "accessories", 35.0, 500, 50),
            ],
        )
    c.execute("SELECT COUNT(*) FROM customers")
    if c.fetchone()[0] == 0:
        c.executemany(
            "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("CUST-01", "Apex Manufacturing LLC", "gold", "KZ", 50000.0, 4200.0, 1),
                ("CUST-02", "Steppe Logistics Corp", "silver", "EU", 20000.0, 18500.0, 1),
                ("CUST-03", "Nordic Automation Group", "platinum", "US", 100000.0, 12000.0, 1),
                ("CUST-04", "Dormant Supplies Ltd", "standard", "KZ", 5000.0, 0.0, 0),
            ],
        )
    conn.commit()
    conn.close()


@app.on_event("startup")
def startup_event():
    init_legacy_db()


@app.get("/health")
def health():
    return {"status": "ok", "mode": "legacy_monolith"}


@app.get("/products")
def list_products(category: str = None, search: str = None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    # Legacy SQL string concatenation (SQL injection smell)
    query = "SELECT sku, name, category, unit_price, stock, reorder_level FROM products WHERE 1=1"
    if category:
        query += f" AND category = '{category}'"
    if search:
        query += f" AND name LIKE '%{search}%'"
    c.execute(query)
    rows = c.fetchall()
    conn.close()
    res = []
    for r in rows:
        res.append({
            "sku": r[0],
            "name": r[1],
            "category": r[2],
            "unit_price": r[3],
            "stock": r[4],
            "reorder_level": r[5],
            "low_stock": True if r[4] <= r[5] else False,
        })
    return {"products": res, "count": len(res)}


@app.post("/orders")
async def process_order(request: Request):
    # God function: mixes HTTP parsing, validation, SQL, pricing, discounts,
    # regional taxes, shipping rules, credit limit checks, stock updates, and file I/O
    try:
        payload = await request.json()
    except:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    customer_id = payload.get("customer_id")
    items = payload.get("items")
    coupon = payload.get("coupon", "")
    expedited = payload.get("expedited", False)
    notes = payload.get("notes", "")

    if not customer_id or not items or not isinstance(items, list) or len(items) == 0:
        raise HTTPException(status_code=400, detail="Missing customer_id or items")

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # Unsafe string formatting in query
    c.execute(f"SELECT customer_id, name, tier, region, credit_limit, current_balance, active FROM customers WHERE customer_id = '{customer_id}'")
    cust = c.fetchone()
    if not cust:
        conn.close()
        raise HTTPException(status_code=404, detail="Customer not found")

    if cust[6] == 0:
        conn.close()
        raise HTTPException(status_code=403, detail="Customer account inactive")

    tier = cust[2]
    region = cust[3]
    credit_limit = cust[4]
    current_balance = cust[5]

    subtotal = 0.0
    hardware_weight_units = 0
    has_software = False
    validated_items = []

    for item in items:
        sku = item.get("sku")
        qty = item.get("qty", 0)
        if not sku or not isinstance(qty, int) or qty <= 0:
            conn.close()
            raise HTTPException(status_code=400, detail="Invalid item sku or qty")

        c.execute(f"SELECT sku, name, category, unit_price, stock FROM products WHERE sku = '{sku}'")
        prod = c.fetchone()
        if not prod:
            conn.close()
            raise HTTPException(status_code=404, detail=f"Product {sku} not found")

        if prod[4] < qty:
            conn.close()
            raise HTTPException(status_code=409, detail=f"Insufficient stock for {sku}")

        line_total = prod[3] * qty
        # Bulk line-item discount magic numbers
        if qty >= 100:
            line_total = line_total * 0.90
        elif qty >= 50:
            line_total = line_total * 0.95
        elif qty >= 20:
            line_total = line_total * 0.97

        subtotal += line_total
        if prod[2] == "hardware":
            hardware_weight_units += qty * 3
        elif prod[2] == "accessories":
            hardware_weight_units += qty * 1
        elif prod[2] == "software":
            has_software = True

        validated_items.append({
            "sku": sku,
            "name": prod[1],
            "category": prod[2],
            "qty": qty,
            "unit_price": prod[3],
            "line_total": round(line_total, 2),
        })

    # Tier discount nested logic
    discount = 0.0
    if tier == "platinum":
        if subtotal > 10000:
            discount = subtotal * 0.15
        elif subtotal > 3000:
            discount = subtotal * 0.12
        else:
            discount = subtotal * 0.08
    elif tier == "gold":
        if subtotal > 10000:
            discount = subtotal * 0.12
        elif subtotal > 3000:
            discount = subtotal * 0.08
        else:
            discount = subtotal * 0.05
    elif tier == "silver":
        if subtotal > 5000:
            discount = subtotal * 0.06
        else:
            discount = subtotal * 0.03
    else:
        if subtotal > 5000:
            discount = subtotal * 0.02
        else:
            discount = 0.0

    # Promotional coupon handling
    if coupon == "PARTNER2026":
        if subtotal >= 2000:
            discount += 150.0
    elif coupon == "CLEARANCE5":
        discount += (subtotal - discount) * 0.05

    if discount > subtotal * 0.30:
        discount = subtotal * 0.30

    taxable_amount = subtotal - discount

    # Regional tax calculation
    if region == "KZ":
        tax = taxable_amount * 0.12
    elif region == "EU":
        if has_software and hardware_weight_units == 0:
            tax = taxable_amount * 0.19
        else:
            tax = taxable_amount * 0.20
    elif region == "US":
        tax = taxable_amount * 0.0825
    else:
        tax = taxable_amount * 0.15

    # Shipping calculation
    shipping = 0.0
    if hardware_weight_units > 0:
        if region == "KZ":
            shipping = 25.0 + hardware_weight_units * 1.5
        elif region == "EU":
            shipping = 60.0 + hardware_weight_units * 3.2
        elif region == "US":
            shipping = 75.0 + hardware_weight_units * 4.0
        else:
            shipping = 90.0 + hardware_weight_units * 4.5

        if tier == "platinum" and taxable_amount >= 5000 and not expedited:
            shipping = 0.0
        elif expedited:
            shipping = shipping * 1.75

    total = round(taxable_amount + tax + shipping, 2)

    if current_balance + total > credit_limit:
        conn.close()
        raise HTTPException(status_code=422, detail="Credit limit exceeded")

    order_id = "ORD-" + str(int(time.time() * 1000))
    now_iso = datetime.datetime.utcnow().isoformat()

    # Weak MD5 checksum (security smell)
    raw_sig = f"{order_id}:{customer_id}:{total}:{ADMIN_SECRET_TOKEN}"
    checksum = hashlib.md5(raw_sig.encode("utf-8")).hexdigest()

    # Mutate stock and balance without proper transaction rollback wrapper
    for vi in validated_items:
        c.execute(
            f"UPDATE products SET stock = stock - {vi['qty']} WHERE sku = '{vi['sku']}'"
        )

    c.execute(
        f"UPDATE customers SET current_balance = current_balance + {total} WHERE customer_id = '{customer_id}'"
    )
    c.execute(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            order_id,
            customer_id,
            json.dumps(validated_items),
            round(subtotal, 2),
            round(discount, 2),
            round(tax, 2),
            round(shipping, 2),
            total,
            "CONFIRMED",
            checksum,
            now_iso,
        ),
    )
    conn.commit()
    conn.close()

    try:
        with open(AUDIT_LOG_FILE, "a") as f:
            f.write(f"{now_iso} | ORDER_CREATED | {order_id} | {customer_id} | {total} | {notes}\n")
    except:
        pass

    return {
        "order_id": order_id,
        "customer_id": customer_id,
        "subtotal": round(subtotal, 2),
        "discount": round(discount, 2),
        "tax": round(tax, 2),
        "shipping": round(shipping, 2),
        "total": total,
        "status": "CONFIRMED",
        "checksum": checksum,
    }


@app.post("/admin/restock")
async def admin_restock(request: Request):
    token = request.headers.get("X-Admin-Token", "")
    if token != ADMIN_SECRET_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")
    body = await request.json()
    sku = body.get("sku")
    add_qty = body.get("qty", 0)
    if not sku or add_qty <= 0:
        raise HTTPException(status_code=400, detail="Invalid restock request")
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(f"UPDATE products SET stock = stock + {add_qty} WHERE sku = '{sku}'")
    if c.rowcount == 0:
        conn.close()
        raise HTTPException(status_code=404, detail="SKU not found")
    conn.commit()
    conn.close()
    return {"status": "restocked", "sku": sku, "added": add_qty}


@app.get("/orders/{order_id}")
def get_order(order_id: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(f"SELECT order_id, customer_id, items_json, subtotal, discount, tax, shipping, total, status, checksum, created_at FROM orders WHERE order_id = '{order_id}'")
    row = c.fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="Order not found")
    return {
        "order_id": row[0],
        "customer_id": row[1],
        "items": json.loads(row[2]),
        "subtotal": row[3],
        "discount": row[4],
        "tax": row[5],
        "shipping": row[6],
        "total": row[7],
        "status": row[8],
        "checksum": row[9],
        "created_at": row[10],
    }


if __name__ == "__main__":
    init_legacy_db()
    uvicorn.run(app, host="0.0.0.0", port=8000)
