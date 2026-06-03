"""
SQLAlchemy ORM models — defines every table in the database.
Schema matches Section 4 of the Master Technical Spec exactly.
"""
from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Float, Boolean,
    DateTime, Date, Text, UniqueConstraint, ForeignKey,
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


class Review(Base):
    """Every raw bank review from the JuheAPI corpus after preprocessing."""
    __tablename__ = "reviews"

    id = Column(Integer, primary_key=True, autoincrement=True)
    review_id = Column(String(255), unique=True, nullable=False, index=True)
    bank_name = Column(String(100), nullable=False, index=True)
    raw_text = Column(Text, nullable=False)
    clean_text = Column(Text, nullable=False)
    star_rating = Column(Integer, nullable=True)   # 1–5, NULL if missing
    review_date = Column(Date, nullable=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    prediction = relationship("Prediction", back_populates="review", uselist=False)
    cluster_memberships = relationship("ClusterReview", back_populates="review")

    def __repr__(self) -> str:
        return f"<Review id={self.review_id} bank={self.bank_name}>"


class Prediction(Base):
    """One sentiment prediction per review."""
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    review_id = Column(
        String(255),
        ForeignKey("reviews.review_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    sentiment_label = Column(String(20), nullable=False)   # positive / negative / neutral
    confidence = Column(Float, nullable=False)              # 0.0 – 1.0
    model_version = Column(String(100), nullable=False)    # e.g. afroberta-v1
    predicted_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    review = relationship("Review", back_populates="prediction")

    def __repr__(self) -> str:
        return (
            f"<Prediction review_id={self.review_id} "
            f"label={self.sentiment_label} conf={self.confidence:.2f}>"
        )


class Cluster(Base):
    """One discovered issue cluster from BERTopic."""
    __tablename__ = "clusters"

    id = Column(Integer, primary_key=True, autoincrement=True)
    cluster_id = Column(Integer, nullable=False, index=True)   # BERTopic topic number (-1 = noise)
    label = Column(String(200), nullable=False)                # Human-readable e.g. "OTP failures"
    top_keywords = Column(Text, nullable=False)                # JSON array of top 10 keywords
    review_count = Column(Integer, nullable=False, default=0)
    model_run_id = Column(String(36), nullable=False, index=True)  # UUID of clustering run
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    memberships = relationship("ClusterReview", back_populates="cluster")

    def __repr__(self) -> str:
        return f"<Cluster id={self.cluster_id} label={self.label!r} count={self.review_count}>"


class ClusterReview(Base):
    """Junction table: which review belongs to which cluster."""
    __tablename__ = "cluster_reviews"
    __table_args__ = (
        UniqueConstraint("review_id", "cluster_id", name="uq_cluster_review"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    review_id = Column(
        String(255),
        ForeignKey("reviews.review_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    cluster_id = Column(
        Integer,
        ForeignKey("clusters.cluster_id"),
        nullable=False,
        index=True,
    )
    is_representative = Column(Boolean, default=False, nullable=False)

    # Relationships
    review = relationship("Review", back_populates="cluster_memberships")
    cluster = relationship("Cluster", back_populates="memberships")

    def __repr__(self) -> str:
        return f"<ClusterReview review={self.review_id} cluster={self.cluster_id}>"


class ModelRun(Base):
    """Tracks every training, inference, or clustering run."""
    __tablename__ = "model_runs"

    id = Column(String(36), primary_key=True)          # UUID
    run_type = Column(String(50), nullable=False)      # training / inference / clustering
    model_name = Column(String(100), nullable=False)   # e.g. afroberta, xlm-r, tfidf-lr
    macro_f1 = Column(Float, nullable=True)
    params = Column(Text, nullable=True)               # JSON of hyperparameters
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    def __repr__(self) -> str:
        return f"<ModelRun type={self.run_type} model={self.model_name} f1={self.macro_f1}>"
