import mysql.connector

def db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="poonam@#123$&",
        database="face_attendance"
    )