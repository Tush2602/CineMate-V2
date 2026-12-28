import os
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

#Getting the project root path 
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_DIR = os.path.join(DATA_DIR, "db")
os.makedirs(DB_DIR, exist_ok=True)

DB_PATH = os.path.join(DB_DIR, "cinemate.db")
DB_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(DB_URL, connect_args={"check_same_thread": False}, echo=False)

#Session
SessionLocal =sessionmaker(bind=engine, autocommit=False, autoflush=False)

#base -> all orm models inherit from this
Base = declarative_base()   #Creates the parent class for SQLAlchemy ORM models.

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def _migrate_recommendations(table):
    """Older databases have a UNIQUE index on user_idx, which blocks logging more than one row per user."""
    for index in inspect(engine).get_indexes(table.name):
        if index["unique"] and index["column_names"] == ["user_idx"]:
            with engine.begin() as conn:
                conn.execute(text(f'DROP INDEX "{index["name"]}"'))
    for index in table.indexes:
        index.create(bind=engine, checkfirst=True)

def init_db():
    # Import models so Base knows about them
    from db import models
    Base.metadata.create_all(bind=engine)
    _migrate_recommendations(models.Recommendation.__table__)
    print(f"Database initialised at : {DB_PATH}")

if __name__ == "__main__":
    init_db()

    
