from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash
)

import sqlite3
import joblib
import pandas as pd

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

app = Flask(__name__)

app.secret_key = "change-this-secret-key"

# Load machine learning model
model = joblib.load("models/fraud_model.pkl")

FEATURES = [
    "amount",
    "transaction_hour",
    "location_mismatch",
    "device_change",
    "failed_attempts",
    "transaction_frequency",
    "account_age",
    "international"
]


# Database connection
def get_db():
    conn = sqlite3.connect("fraud_detection.db")
    conn.row_factory = sqlite3.Row
    return conn


# Create tables
def create_tables():

    conn = get_db()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT UNIQUE,
            password TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            amount REAL,
            fraud_probability REAL,
            status TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


# Home route
@app.route("/")
def home():

    if "user_id" not in session:
        return redirect(url_for("login"))

    return redirect(url_for("dashboard"))


# Registration
@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]

        hashed_password = generate_password_hash(password)

        try:

            conn = get_db()

            conn.execute(
                "INSERT INTO users(name,email,password) VALUES(?,?,?)",
                (name, email, hashed_password)
            )

            conn.commit()
            conn.close()

            flash("Registration successful!")

            return redirect(url_for("login"))

        except sqlite3.IntegrityError:

            flash("Email already registered!")

    return render_template("register.html")


# Login
@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form["email"]
        password = request.form["password"]

        conn = get_db()

        user = conn.execute(
            "SELECT * FROM users WHERE email=?",
            (email,)
        ).fetchone()

        conn.close()

        if user and check_password_hash(
            user["password"], password
        ):

            session["user_id"] = user["id"]

            return redirect(url_for("dashboard"))

        flash("Invalid login details!")

    return render_template("login.html")


# Dashboard
@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = get_db()

    transactions = conn.execute(
        "SELECT * FROM transactions WHERE user_id=?",
        (session["user_id"],)
    ).fetchall()

    total = len(transactions)

    fraud_count = sum(
        1 for t in transactions if t["status"] == "Suspicious"
    )

    conn.close()

    return render_template(
        "dashboard.html",
        total=total,
        fraud_count=fraud_count,
        safe_count=total-fraud_count
    )


# Transaction detection
@app.route("/transaction", methods=["GET", "POST"])
def transaction():

    if "user_id" not in session:
        return redirect(url_for("login"))

    result = None

    if request.method == "POST":

        values = {
            "amount": float(request.form["amount"]),
            "transaction_hour": int(request.form["transaction_hour"]),
            "location_mismatch": int(request.form["location_mismatch"]),
            "device_change": int(request.form["device_change"]),
            "failed_attempts": int(request.form["failed_attempts"]),
            "transaction_frequency": int(request.form["transaction_frequency"]),
            "account_age": int(request.form["account_age"]),
            "international": int(request.form["international"])
        }

        # Prepare model input
        input_data = pd.DataFrame(
            [[values[f] for f in FEATURES]],
            columns=FEATURES
        )

        probability = model.predict_proba(
            input_data
        )[0][1]

        risk_score = round(probability * 100, 2)

        status = (
            "Suspicious"
            if probability >= 0.5
            else "Safe"
        )

        conn = get_db()

        conn.execute("""
            INSERT INTO transactions
            (user_id, amount, fraud_probability, status)
            VALUES (?, ?, ?, ?)
        """, (
            session["user_id"],
            values["amount"],
            risk_score,
            status
        ))

        conn.commit()
        conn.close()

        result = {
            "status": status,
            "risk_score": risk_score
        }

    return render_template(
        "transaction.html",
        result=result
    )


# Transaction history
@app.route("/history")
def history():

    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = get_db()

    records = conn.execute(
        "SELECT * FROM transactions WHERE user_id=? ORDER BY id DESC",
        (session["user_id"],)
    ).fetchall()

    conn.close()

    return render_template(
        "history.html",
        records=records
    )


# Fraud reports
@app.route("/fraud-report")
def fraud_report():

    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = get_db()

    records = conn.execute("""
        SELECT * FROM transactions
        WHERE user_id=? AND status='Suspicious'
        ORDER BY id DESC
    """, (session["user_id"],)).fetchall()

    conn.close()

    return render_template(
        "fraud_report.html",
        records=records
    )


# Logout
@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


if __name__ == "__main__":

    create_tables()

    app.run(debug=True)