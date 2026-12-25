
import hashlib
import secrets
import hmac

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, EmailStr

from database import get_connection


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"]
)


# PASSWORD HASHING
def hash_password(password, salt=None):

    if salt is None:
        salt = secrets.token_hex(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        310000
    ).hex()

    return password_hash, salt


# REQUEST MODELS
class RegisterRequest(BaseModel):
    full_name: str
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


# REGISTER API
@router.post("/register")
def register_user(user: RegisterRequest):

    full_name = user.full_name.strip()
    email = str(user.email).lower().strip()

    if not full_name:
        raise HTTPException(400, "Full name is required")

    if len(user.password) < 8:
        raise HTTPException(400, "Password must contain at least 8 characters")

    password_hash, password_salt = hash_password(user.password)

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO users
            (full_name, email, password_hash, password_salt)
            VALUES (?, ?, ?, ?)
        """, (
            full_name,
            email,
            password_hash,
            password_salt
        ))

        connection.commit()

        return {
            "status": "success",
            "message": "Account created successfully!"
        }

    except Exception as error:

        if "UNIQUE constraint failed" in str(error):
            raise HTTPException(409, "Email already registered")

        raise HTTPException(500, "Unable to create account")

    finally:
        connection.close()


# LOGIN API
@router.post("/login")
def login_user(user: LoginRequest):

    email = str(user.email).lower().strip()

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT id, full_name, email,
                   password_hash, password_salt
            FROM users
            WHERE email = ?
        """, (email,))

        existing_user = cursor.fetchone()

        if existing_user is None:
            raise HTTPException(401, "Invalid email or password")

        entered_hash, _ = hash_password(
            user.password,
            existing_user["password_salt"]
        )

        if not hmac.compare_digest(
            entered_hash,
            existing_user["password_hash"]
        ):
            raise HTTPException(401, "Invalid email or password")

        return {
            "status": "success",
            "message": "Login successful!",
            "user": {
                "id": existing_user["id"],
                "full_name": existing_user["full_name"],
                "email": existing_user["email"]
            }
        }

    finally:
        connection.close()
