"""
JWT Authentication & RBAC — Step 11
Roles: admin, institution, recruiter
All recruiter queries are logged for audit.
"""
import os
import logging
from datetime import datetime, timedelta
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from passlib.context import CryptContext
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from core.database import get_db, User, UserRole

logger = logging.getLogger("auth")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_INSECURE_DEFAULT = "CHANGE_ME_IN_PRODUCTION_USE_RANDOM_64_CHARS"

SECRET_KEY = os.environ.get("JWT_SECRET_KEY")
env = os.environ.get("APP_ENV", "development").lower()
if not SECRET_KEY or SECRET_KEY == _INSECURE_DEFAULT:
    # Fail fast in anything but local development: a known/weak secret means
    # forgeable tokens (HS256). Dev keeps a clearly-marked insecure fallback.
    if env in ("production", "staging"):
        raise RuntimeError(
            "JWT_SECRET_KEY must be set to a strong random value in production. "
            "Generate one with: python -c \"import secrets; print(secrets.token_hex(32))\""
        )
    SECRET_KEY = "dev-insecure-secret-do-not-use-in-prod"

ALGORITHM   = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.environ.get("JWT_EXPIRE_MINUTES", 480))  # 8 hours

pwd_context    = CryptContext(schemes=["pbkdf2_sha256", "bcrypt"], deprecated="auto")
oauth2_scheme  = OAuth2PasswordBearer(tokenUrl="/auth/login", auto_error=False)


# ---------------------------------------------------------------------------
# Password utilities
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return pwd_context.verify(plain, hashed)
    except Exception:
        return False
# ---------------------------------------------------------------------------
# Token utilities
# ---------------------------------------------------------------------------

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire    = datetime.utcnow() + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> Optional[dict]:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        return None


# ---------------------------------------------------------------------------
# FastAPI dependency — get current user (optional for backward compat)
# ---------------------------------------------------------------------------

async def get_current_user(
    token: Optional[str] = Depends(oauth2_scheme),
    db: Session          = Depends(get_db),
) -> Optional[User]:
    """
    Extracts the user from the JWT token.
    Returns None if no token (allows unauthenticated access in dev mode).
    """
    if not token:
        return None

    payload = decode_token(token)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=401, detail="Token missing subject")

    user = db.get(User, int(user_id))
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User not found or inactive")

    return user


async def require_auth(current_user: Optional[User] = Depends(get_current_user)) -> User:
    """Hard requirement — endpoint needs a valid user."""
    if current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return current_user


def require_role(*roles: UserRole):
    """Factory for role-based access control decorators."""
    async def checker(current_user: User = Depends(require_auth)) -> User:
        if current_user.role not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Required role: {[r.value for r in roles]}. Your role: {current_user.role.value}",
            )
        return current_user
    return checker


# Convenience aliases
require_admin       = require_role(UserRole.ADMIN)
require_institution = require_role(UserRole.ADMIN, UserRole.INSTITUTION)
require_recruiter   = require_role(UserRole.ADMIN, UserRole.RECRUITER)
require_developer   = require_role(UserRole.ADMIN, UserRole.DEVELOPER)


# ---------------------------------------------------------------------------
# Audit logging
# ---------------------------------------------------------------------------

def log_recruiter_query(user: Optional[User], action: str, details: str, db: Session):
    """Log every recruiter search/action for audit trail."""
    if user is None:
        return
    if user.role in (UserRole.RECRUITER, UserRole.ADMIN):
        from core.database import PipelineLog
        db.add(PipelineLog(
            student_id  = f"recruiter:{user.id}",
            phase       = action,
            status      = "audit",
            error_message = f"user={user.username} | {details}",
        ))
        db.commit()
        logger.info(f"[AUDIT] user={user.username} action={action} details={details}")
