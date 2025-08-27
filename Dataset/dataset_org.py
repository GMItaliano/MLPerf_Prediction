class db_org:
    def __init__(self, db):
        self.db = db

    def connect(self):
        self.db.connect()

    def disconnect(self):
        self.db.disconnect()

    def execute_query(self, query):
        pass
    