from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS
from common import get_spark, BUCKET, SILVER_PATH, GOLD_BASE, write_hudi

spark = get_spark("als_reco")
spark.sparkContext.setLogLevel("WARN")

# 1. Lire la Silver (Hudi)
silver = spark.read.format("hudi").load(SILVER_PATH)

# 2. Matrice client x produit (feedback implicite)
#    log1p amortit les achats en gros (ex: 80 000 unités) qui fausseraient ALS
pairs = (silver.groupBy("customer_id", "product_id")
         .agg(F.log1p(F.sum("quantity")).cast("float").alias("score"))
         .cache())
print("Couples client-produit :", pairs.count())

# 3. ALS exige des entiers : on indexe les identifiants texte
u_model = StringIndexer(inputCol="customer_id", outputCol="user_idx").fit(pairs)
i_model = StringIndexer(inputCol="product_id", outputCol="item_idx").fit(pairs)
data = (i_model.transform(u_model.transform(pairs))
        .withColumn("user_idx", F.col("user_idx").cast("int"))
        .withColumn("item_idx", F.col("item_idx").cast("int")))

# 4. Entraînement ALS en mode implicite
als = ALS(userCol="user_idx", itemCol="item_idx", ratingCol="score",
          implicitPrefs=True, rank=10, maxIter=10, regParam=0.1, alpha=40.0,
          nonnegative=True, coldStartStrategy="drop", seed=42)
model = als.fit(data)

# 5. Top 30 par client, puis retrait des produits déjà achetés, puis top 5
recs = model.recommendForAllUsers(30)
flat = (recs.select("user_idx", F.explode("recommendations").alias("r"))
        .select("user_idx", F.col("r.item_idx").alias("item_idx"),
                F.col("r.rating").cast("double").alias("score")))

users_map = spark.createDataFrame(list(enumerate(u_model.labels)), ["user_idx", "customer_id"])
items_map = spark.createDataFrame(list(enumerate(i_model.labels)), ["item_idx", "product_id"])

w = Window.partitionBy("customer_id").orderBy(F.col("score").desc(), "product_id")
reco = (flat.join(users_map, "user_idx").join(items_map, "item_idx")
        .join(pairs.select("customer_id", "product_id"),
              ["customer_id", "product_id"], "left_anti")
        .withColumn("rank", F.row_number().over(w))
        .filter("rank <= 5")
        .withColumn("source", F.lit("als"))
        .select("customer_id", "product_id", "rank", "score", "source"))

# 6. Écriture Gold (même logique que save_gold de ton camarade)
out = (reco.withColumn("gold_key", F.concat_ws("|", "customer_id", "product_id"))
       .withColumn("updated_at", F.current_timestamp()))
write_hudi(out, "gold_recommendations", f"{GOLD_BASE}/gold_recommendations",
           key="gold_key", precombine="updated_at", mode="overwrite")
reco.write.mode("overwrite").parquet(f"{BUCKET}/gold/_export/gold_recommendations")

print("Lignes écrites :", reco.count())
reco.orderBy("customer_id", "rank").show(10, truncate=False)
print("ALS OK")