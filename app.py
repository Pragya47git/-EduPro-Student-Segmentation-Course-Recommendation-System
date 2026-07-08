import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="EduPro Learner Segmentation",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 EduPro Student Segmentation & Course Recommendation System")
st.caption("Learner profiling, clustering, and personalized course recommendations")

# -----------------------------
# Data Loading
# -----------------------------
@st.cache_data
def load_data(file_path):
    xls = pd.ExcelFile(file_path)
    sheet_names = xls.sheet_names

    def find_sheet(possible_names):
        for s in sheet_names:
            clean = s.strip().lower()
            for p in possible_names:
                if p in clean:
                    return s
        return None

    users_sheet = find_sheet(["users"])
    courses_sheet = find_sheet(["courses"])
    transactions_sheet = find_sheet(["transactions"])
    teachers_sheet = find_sheet(["teachers"])

    users = pd.read_excel(file_path, sheet_name=users_sheet)
    courses = pd.read_excel(file_path, sheet_name=courses_sheet)
    transactions = pd.read_excel(file_path, sheet_name=transactions_sheet)

    teachers = None
    if teachers_sheet:
        teachers = pd.read_excel(file_path, sheet_name=teachers_sheet)

    return users, courses, transactions, teachers


def parse_transaction_date(series):
    series = series.astype(str).str.replace(r"[^0-9]", "", regex=True)

    def try_parse(x):
        if pd.isna(x) or x == "":
            return pd.NaT
        if len(x) in [7, 8]:
            for dayfirst in [True, False]:
                try:
                    dt = pd.to_datetime(x, format="%d%m%Y", errors="raise")
                    return dt
                except:
                    pass
                try:
                    dt = pd.to_datetime(x, format="%m%d%Y", errors="raise")
                    return dt
                except:
                    pass
            try:
                return pd.to_datetime(x, errors="coerce", dayfirst=True)
            except:
                return pd.NaT
        return pd.to_datetime(x, errors="coerce", dayfirst=True)

    return series.apply(try_parse)


# -----------------------------
# Feature Engineering
# -----------------------------
def build_learner_features(users, courses, transactions):
    users = users.copy()
    courses = courses.copy()
    transactions = transactions.copy()

    users.columns = users.columns.str.strip()
    courses.columns = courses.columns.str.strip()
    transactions.columns = transactions.columns.str.strip()

    for col in ["UserID", "CourseID"]:
        if col in users.columns:
            users[col] = users[col].astype(str).str.strip()
        if col in courses.columns:
            courses[col] = courses[col].astype(str).str.strip()
        if col in transactions.columns:
            transactions[col] = transactions[col].astype(str).str.strip()

    if "Amount" in transactions.columns:
        transactions["Amount"] = pd.to_numeric(transactions["Amount"], errors="coerce").fillna(0)

    if "TransactionDate" in transactions.columns:
        transactions["ParsedDate"] = parse_transaction_date(transactions["TransactionDate"])
    else:
        transactions["ParsedDate"] = pd.NaT

    df = transactions.merge(courses, on="CourseID", how="left").merge(users, on="UserID", how="left")

    # User-level metrics
    grp = df.groupby("UserID")

    learner = grp.agg(
        total_courses_enrolled=("CourseID", "count"),
        unique_categories=("CourseCategory", "nunique"),
        unique_levels=("CourseLevel", "nunique"),
        avg_course_rating_enrolled=("CourseRating", "mean"),
        avg_spending=("Amount", "mean"),
        total_spending=("Amount", "sum"),
        paid_courses=("Amount", lambda x: (x > 0).sum()),
        free_courses=("Amount", lambda x: (x == 0).sum())
    ).reset_index()

    # Enrollment frequency
    date_stats = grp["ParsedDate"].agg(["min", "max"]).reset_index()
    date_stats["active_days"] = (date_stats["max"] - date_stats["min"]).dt.days
    date_stats["active_days"] = date_stats["active_days"].fillna(0)
    learner = learner.merge(date_stats[["UserID", "active_days"]], on="UserID", how="left")
    learner["enrollment_frequency"] = learner["total_courses_enrolled"] / (learner["active_days"] + 1)

    # Preferred category
    pref_cat = (
        df.groupby(["UserID", "CourseCategory"])
        .size()
        .reset_index(name="cnt")
        .sort_values(["UserID", "cnt", "CourseCategory"], ascending=[True, False, True])
        .drop_duplicates("UserID")
        [["UserID", "CourseCategory"]]
        .rename(columns={"CourseCategory": "preferred_category"})
    )

    # Preferred level
    pref_level = (
        df.groupby(["UserID", "CourseLevel"])
        .size()
        .reset_index(name="cnt")
        .sort_values(["UserID", "cnt", "CourseLevel"], ascending=[True, False, True])
        .drop_duplicates("UserID")
        [["UserID", "CourseLevel"]]
        .rename(columns={"CourseLevel": "preferred_level"})
    )

    # Diversity score
    learner["diversity_score"] = learner["unique_categories"]

    # Learning depth index
    level_counts = pd.crosstab(df["UserID"], df["CourseLevel"]).reset_index()
    for col in ["Beginner", "Intermediate", "Advanced"]:
        if col not in level_counts.columns:
            level_counts[col] = 0

    level_counts["learning_depth_index"] = (
        (level_counts["Advanced"] + 0.5 * level_counts["Intermediate"]) /
        (level_counts["Beginner"] + level_counts["Intermediate"] + level_counts["Advanced"] + 1e-6)
    )

    learner = learner.merge(pref_cat, on="UserID", how="left")
    learner = learner.merge(pref_level, on="UserID", how="left")
    learner = learner.merge(level_counts[["UserID", "learning_depth_index"]], on="UserID", how="left")
    learner = learner.merge(users[["UserID", "Age", "Gender"]], on="UserID", how="left")

    learner["avg_courses_per_category"] = (
        learner["total_courses_enrolled"] / learner["unique_categories"].replace(0, 1)
    )

    learner["avg_course_rating_enrolled"] = learner["avg_course_rating_enrolled"].fillna(0)
    learner["learning_depth_index"] = learner["learning_depth_index"].fillna(0)

    return df, learner


# -----------------------------
# Clustering
# -----------------------------
def prepare_cluster_data(learner):
    model_df = learner.copy()

    numeric_cols = [
        "Age",
        "total_courses_enrolled",
        "avg_courses_per_category",
        "enrollment_frequency",
        "avg_course_rating_enrolled",
        "avg_spending",
        "total_spending",
        "diversity_score",
        "learning_depth_index",
        "paid_courses",
        "free_courses"
    ]

    for c in numeric_cols:
        if c not in model_df.columns:
            model_df[c] = 0

    model_df["Age"] = pd.to_numeric(model_df["Age"], errors="coerce").fillna(model_df["Age"].median())
    model_df["Gender"] = model_df["Gender"].fillna("Unknown")
    model_df["preferred_category"] = model_df["preferred_category"].fillna("Unknown")
    model_df["preferred_level"] = model_df["preferred_level"].fillna("Unknown")

    encoded = pd.get_dummies(
        model_df[numeric_cols + ["Gender", "preferred_category", "preferred_level"]],
        drop_first=False
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(encoded)

    return model_df, encoded, X_scaled


def choose_k(X_scaled, min_k=2, max_k=6):
    results = []
    for k in range(min_k, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        results.append((k, sil))
    best_k = max(results, key=lambda x: x[1])[0]
    return best_k, results


def fit_clusters(model_df, X_scaled, k):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    model_df["Cluster"] = labels
    return model_df, model


def label_segments(cluster_summary):
    labels = {}
    for idx, row in cluster_summary.iterrows():
        if row["diversity_score"] >= cluster_summary["diversity_score"].median() and row["learning_depth_index"] < cluster_summary["learning_depth_index"].median():
            labels[row["Cluster"]] = "Explorers"
        elif row["learning_depth_index"] >= cluster_summary["learning_depth_index"].quantile(0.75):
            labels[row["Cluster"]] = "Advanced Specialists"
        elif row["total_spending"] >= cluster_summary["total_spending"].quantile(0.75):
            labels[row["Cluster"]] = "High-Value Learners"
        else:
            labels[row["Cluster"]] = "Focused Learners"
    return labels


# -----------------------------
# Recommendation Engine
# -----------------------------
def recommend_courses(user_id, learner_df, interaction_df, courses_df, top_n=5, category_filter=None, level_filter=None):
    user_row = learner_df[learner_df["UserID"] == user_id]
    if user_row.empty:
        return pd.DataFrame()

    cluster = user_row.iloc[0]["Cluster"]
    pref_cat = user_row.iloc[0].get("preferred_category", None)
    pref_level = user_row.iloc[0].get("preferred_level", None)

    enrolled_courses = set(interaction_df[interaction_df["UserID"] == user_id]["CourseID"].astype(str))

    cluster_users = set(learner_df[learner_df["Cluster"] == cluster]["UserID"].astype(str))
    cluster_tx = interaction_df[interaction_df["UserID"].astype(str).isin(cluster_users)]

    pop = cluster_tx.groupby("CourseID").agg(
        cluster_popularity=("UserID", "count"),
        avg_amount=("Amount", "mean")
    ).reset_index()

    rec = courses_df.copy()
    rec["CourseID"] = rec["CourseID"].astype(str)
    rec = rec[~rec["CourseID"].isin(enrolled_courses)]
    rec = rec.merge(pop, on="CourseID", how="left")

    rec["cluster_popularity"] = rec["cluster_popularity"].fillna(0)
    rec["avg_amount"] = rec["avg_amount"].fillna(0)
    rec["CourseRating"] = pd.to_numeric(rec["CourseRating"], errors="coerce").fillna(0)

    rec["cat_match"] = (rec["CourseCategory"] == pref_cat).astype(int)
    rec["level_match"] = (rec["CourseLevel"] == pref_level).astype(int)

    if category_filter and category_filter != "All":
        rec = rec[rec["CourseCategory"] == category_filter]
    if level_filter and level_filter != "All":
        rec = rec[rec["CourseLevel"] == level_filter]

    rec["score"] = (
        rec["cluster_popularity"] * 0.40 +
        rec["CourseRating"] * 0.35 +
        rec["cat_match"] * 2.0 +
        rec["level_match"] * 1.5
    )

    rec = rec.sort_values(["score", "CourseRating", "cluster_popularity"], ascending=False)

    return rec[[
        "CourseID", "CourseName", "CourseCategory", "CourseType",
        "CourseLevel", "CourseRating", "CoursePrice", "score"
    ]].head(top_n)


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Upload EduPro Excel file",
    type=["xlsx"]
)

default_file = "EduPro Online Platform.xlsx"
file_path = None

if uploaded_file is not None:
    file_path = uploaded_file
elif Path(default_file).exists():
    file_path = default_file

if file_path is None:
    st.warning("Please upload the EduPro Excel dataset to continue.")
    st.stop()

# -----------------------------
# Main Processing
# -----------------------------
users, courses, transactions, teachers = load_data(file_path)
interaction_df, learner_df = build_learner_features(users, courses, transactions)
model_df, encoded_df, X_scaled = prepare_cluster_data(learner_df)
best_k, k_scores = choose_k(X_scaled, 2, 6)

k = st.sidebar.slider("Number of clusters", 2, 6, best_k)

clustered_df, km_model = fit_clusters(model_df, X_scaled, k)

cluster_summary = (
    clustered_df.groupby("Cluster")
    .agg(
        learners=("UserID", "count"),
        avg_age=("Age", "mean"),
        total_courses_enrolled=("total_courses_enrolled", "mean"),
        diversity_score=("diversity_score", "mean"),
        learning_depth_index=("learning_depth_index", "mean"),
        total_spending=("total_spending", "mean"),
        avg_course_rating_enrolled=("avg_course_rating_enrolled", "mean")
    )
    .reset_index()
)

segment_labels = label_segments(cluster_summary)
clustered_df["SegmentName"] = clustered_df["Cluster"].map(segment_labels)
cluster_summary["SegmentName"] = cluster_summary["Cluster"].map(segment_labels)

# -----------------------------
# KPIs
# -----------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Learners", f"{clustered_df['UserID'].nunique():,}")
c2.metric("Total Courses", f"{courses['CourseID'].nunique():,}")
c3.metric("Total Transactions", f"{transactions.shape[0]:,}")
c4.metric("Best Silhouette", f"{max([s for _, s in k_scores]):.3f}")

# -----------------------------
# Tabs
# -----------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "Learner Segments",
    "Cluster Explorer",
    "Recommendations",
    "Data Preview"
])

with tab1:
    st.subheader("Cluster Quality")
    sil_df = pd.DataFrame(k_scores, columns=["k", "silhouette_score"])
    fig_sil = px.line(
        sil_df,
        x="k",
        y="silhouette_score",
        markers=True,
        title="Silhouette Score by Number of Clusters"
    )
    st.plotly_chart(fig_sil, use_container_width=True)

    st.subheader("Segment Summary")
    st.dataframe(cluster_summary.round(2), use_container_width=True)

    fig_bar = px.bar(
        cluster_summary,
        x="SegmentName",
        y="learners",
        color="SegmentName",
        title="Learners per Segment"
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with tab2:
    st.subheader("Cluster Comparison")
    x_axis = st.selectbox(
        "X-axis",
        ["total_courses_enrolled", "diversity_score", "learning_depth_index", "total_spending", "avg_spending"]
    )
    y_axis = st.selectbox(
        "Y-axis",
        ["total_spending", "learning_depth_index", "avg_course_rating_enrolled", "enrollment_frequency", "avg_spending"],
        index=0
    )

    fig_scatter = px.scatter(
        clustered_df,
        x=x_axis,
        y=y_axis,
        color="SegmentName",
        hover_data=["UserID", "preferred_category", "preferred_level", "Gender", "Age"],
        title="Learner Distribution by Segment"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.subheader("Segment Profiles")
    selected_cluster = st.selectbox(
        "Select Cluster",
        sorted(cluster_summary["Cluster"].unique())
    )
    cluster_data = clustered_df[clustered_df["Cluster"] == selected_cluster]
    st.write(f"**Segment Name:** {segment_labels[selected_cluster]}")
    st.dataframe(cluster_data.head(20), use_container_width=True)

with tab3:
    st.subheader("Personalized Course Recommendations")
    user_ids = sorted(clustered_df["UserID"].astype(str).unique())
    selected_user = st.selectbox("Select Learner", user_ids)

    user_profile = clustered_df[clustered_df["UserID"].astype(str) == selected_user].iloc[0]

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Segment", user_profile["SegmentName"])
    p2.metric("Preferred Category", str(user_profile["preferred_category"]))
    p3.metric("Preferred Level", str(user_profile["preferred_level"]))
    p4.metric("Total Enrollments", int(user_profile["total_courses_enrolled"]))

    cat_options = ["All"] + sorted(courses["CourseCategory"].dropna().astype(str).unique().tolist())
    level_options = ["All"] + sorted(courses["CourseLevel"].dropna().astype(str).unique().tolist())

    colf1, colf2, colf3 = st.columns(3)
    rec_category = colf1.selectbox("Filter by Category", cat_options)
    rec_level = colf2.selectbox("Filter by Level", level_options)
    top_n = colf3.slider("Top N Recommendations", 3, 10, 5)

    recommendations = recommend_courses(
        user_id=selected_user,
        learner_df=clustered_df,
        interaction_df=interaction_df,
        courses_df=courses,
        top_n=top_n,
        category_filter=rec_category,
        level_filter=rec_level
    )

    if recommendations.empty:
        st.info("No recommendations available for the selected filters.")
    else:
        st.dataframe(recommendations.round(2), use_container_width=True)

    st.subheader("Suggested Learning Path")
    if not recommendations.empty:
        path_df = recommendations[["CourseName", "CourseCategory", "CourseLevel", "CourseRating"]].copy()
        path_df.insert(0, "Step", range(1, len(path_df) + 1))
        st.table(path_df)

with tab4:
    st.subheader("Users")
    st.dataframe(users.head(20), use_container_width=True)

    st.subheader("Courses")
    st.dataframe(courses.head(20), use_container_width=True)

    st.subheader("Transactions")
    st.dataframe(transactions.head(20), use_container_width=True)

    st.subheader("Learner Feature Table")
    st.dataframe(clustered_df.head(20), use_container_width=True)