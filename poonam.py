import mysql.connector

# First connect WITHOUT database
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="poonam@#123$&"
)

cursor = db.cursor()
cursor.execute("CREATE DATABASE IF NOT EXISTS attendance")

# Now connect WITH database
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="poonam@#123$&",
    database="attendance"
)

print("Database ready!")
