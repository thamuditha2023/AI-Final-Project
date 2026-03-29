SUBJECTS = ["Mathematics", "Science", "English", "History", "ICT"]

TIPS = {
    "Mathematics": [
        "📐 Practice past papers daily for 30 minutes",
        "🧮 Focus on weak formula areas first",
        "📊 Use Khan Academy for concept videos",
        "✏️ Solve at least 10 problems per session",
    ],
    "Science": [
        "🔬 Draw diagrams for Biology topics",
        "⚗️ Memorize key Chemistry equations",
        "🌍 Use mnemonics for Physics laws",
        "📖 Read each chapter summary twice",
    ],
    "English": [
        "📝 Write one essay per week",
        "📚 Read English newspapers daily",
        "🗣️ Practice speaking for 15 mins/day",
        "✍️ Learn 10 new vocabulary words daily",
    ],
    "History": [
        "🗓️ Create timeline charts for events",
        "🗺️ Use mind maps for each era",
        "📖 Read past paper answers for style",
        "🎯 Focus on cause & effect relationships",
    ],
    "ICT": [
        "💻 Practice practical tasks daily",
        "🔧 Build small projects to apply concepts",
        "📹 Watch tutorial videos on YouTube",
        "📝 Revise theory notes weekly",
    ],
}

def generate_study_plan(marks_dict, available_hours_per_day=6):
    """Generate personalized weekly study plan"""
    total_marks = sum(marks_dict.values())
    avg = total_marks / len(marks_dict)
    
    # Calculate priority weights (lower mark = more hours)
    weights = {}
    for subj, mark in marks_dict.items():
        if mark < 50:
            weights[subj] = 3.0
        elif mark < 65:
            weights[subj] = 2.0
        elif mark < 80:
            weights[subj] = 1.0
        else:
            weights[subj] = 0.5

    total_weight = sum(weights.values())
    daily_allocation = {
        subj: round((w / total_weight) * available_hours_per_day, 1)
        for subj, w in weights.items()
    }

    # Build weekly plan
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekly_plan = {}
    
    sorted_subjects = sorted(marks_dict.items(), key=lambda x: x[1])
    
    for i, day in enumerate(days):
        if day == "Sunday":
            weekly_plan[day] = {"focus": "Revision & Past Papers", "subjects": list(marks_dict.keys()), "hours": 3}
        else:
            # Rotate subjects with priority to weak ones
            day_subjects = []
            hours_left = available_hours_per_day
            for subj, mark in sorted_subjects:
                alloc = min(daily_allocation[subj], hours_left)
                if alloc > 0:
                    day_subjects.append((subj, alloc))
                    hours_left -= alloc
            weekly_plan[day] = {"subjects": day_subjects, "total_hours": available_hours_per_day}

    return weekly_plan, daily_allocation

def get_tips_for_subject(subject, mark):
    tips = TIPS.get(subject, [])
    if mark < 50:
        return tips  # All tips for critical subjects
    return tips[:2]  # Top 2 for others