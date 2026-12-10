from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS
from common import get_spark, SILVER_PATH

spark = get_spark("als_eval")
spark.sparkContext.setLogLevel("WARN")
K = 5

silver = spark.read.format("hudi").load(SILVER_PATH)
pairs = (silver.groupBy("customer_id", "product_id")
         .agg(F.log1p(F.sum("quantity")).cast("float").alias("score"),
              F.sum("quantity").alias("qty")))

# 1. Séparation 80/20
train, test = pairs.randomSplit([0.8, 0.2], seed=42)
train = train.cache()

# On ne garde dans le test que les clients et produits connus de l'entraînement
test = (test.join(train.select("customer_id").distinct(), "customer_id")
            .join(train.select("product_id").distinct(), "product_id")
            .select("customer_id", "product_id").cache())
n_test_users = test.select("customer_id").distinct().count()
print(f"Train : {train.count()} couples | Test : {test.count()} couples | Clients test : {n_test_users}")

train_pairs = train.select("customer_id", "product_id")
n_test = test.groupBy("customer_id").agg(F.count("*").alias("n_test"))


def evaluate(reco, name):
    """Précision@K, rappel@K et taux de réussite, moyennés sur tous les clients du test."""
    hits = (reco.join(test, ["customer_id", "product_id"], "inner")
            .groupBy("customer_id").agg(F.count("*").alias("hits")))
    per_user = (n_test.join(hits, "customer_id", "left").fillna(0, ["hits"])
                .withColumn("precision", F.col("hits") / K)
                .withColumn("recall", F.col("hits") / F.col("n_test"))
                .withColumn("hit", (F.col("hits") > 0).cast("double")))
    m = per_user.agg(F.avg("precision"), F.avg("recall"), F.avg("hit")).first()
    print(f"{name:12s} | precision@{K} = {m[0]:.4f} | recall@{K} = {m[1]:.4f} | hit rate = {m[2]:.4f}")


# 2. Baseline : les produits les plus populaires du train, sans ceux déjà achetés
top = (train.groupBy("product_id").agg(F.sum("qty").alias("pop"))
       .orderBy(F.col("pop").desc()).limit(30))
w_b = Window.partitionBy("customer_id").orderBy(F.col("pop").desc(), "product_id")
baseline = (train_pairs.select("customer_id").distinct().crossJoin(top)
            .join(train_pairs, ["customer_id", "product_id"], "left_anti")
            .withColumn("rank", F.row_number().over(w_b)).filter(f"rank <= {K}"))

# 3. ALS entraîné sur le train uniquement
u_model = StringIndexer(inputCol="customer_id", outputCol="user_idx").fit(train)
i_model = StringIndexer(inputCol="product_id", outputCol="item_idx").fit(train)
data = (i_model.transform(u_model.transform(train))
        .withColumn("user_idx", F.col("user_idx").cast("int"))
        .withColumn("item_idx", F.col("item_idx").cast("int")))
model = ALS(userCol="user_idx", itemCol="item_idx", ratingCol="score",
            implicitPrefs=True, rank=10, maxIter=10, regParam=0.1, alpha=40.0,
            nonnegative=True, coldStartStrategy="drop", seed=42).fit(data)

recs = model.recommendForAllUsers(30)
flat = (recs.select("user_idx", F.explode("recommendations").alias("r"))
        .select("user_idx", F.col("r.item_idx").alias("item_idx"),
                F.col("r.rating").cast("double").alias("s")))
users_map = spark.createDataFrame(list(enumerate(u_model.labels)), ["user_idx", "customer_id"])
items_map = spark.createDataFrame(list(enumerate(i_model.labels)), ["item_idx", "product_id"])
w_a = Window.partitionBy("customer_id").orderBy(F.col("s").desc(), "product_id")
als_reco = (flat.join(users_map, "user_idx").join(items_map, "item_idx")
            .join(train_pairs, ["customer_id", "product_id"], "left_anti")
            .withColumn("rank", F.row_number().over(w_a)).filter(f"rank <= {K}"))

# 4. Résultats
print("\n========== RÉSULTATS ==========")
evaluate(baseline, "Baseline")
evaluate(als_reco, "ALS")
print("EVAL OK")