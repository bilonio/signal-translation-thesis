
# Load data and create training and validation sets
PARTICIPANTS = [f"id{str(i).zfill(2)}" for i in range(1, 26)]  # id01 to id25
# Drop id06, id09, id11, id20, id21
PARTICIPANTS = [pid for pid in PARTICIPANTS if pid not in ["id06", "id09", "id11", "id20", "id21"]]
COURSES = ["courseA", "courseB", "courseC"]