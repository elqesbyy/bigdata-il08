from common import get_spark, BRONZE_PATH, SILVER_PATH, GOLD_BASE

spark = get_spark("check_all")
spark.sparkContext.setLogLevel("WARN")


def verdict(n):
    return "OK" if n > 0 else "VIDE !"


print("\n========== BRONZE ==========")
try:
    bronze = spark.read.parquet(BRONZE_PATH)
    n = bronze.count()
    print(f"Bronze : {n} lignes -> {verdict(n)}")
except Exception as e:
    print("Bronze : introuvable ->", str(e)[:150])

print("\n========== SILVER ==========")
try:
    silver = spark.read.format("hudi").load(SILVER_PATH)
    n = silver.count()
    d = silver.select("interaction_id").distinct().count()
    print(f"Silver : {n} lignes -> {verdict(n)}")
    print(f"Doublons de cle : {n - d} (doit etre 0)")
except Exception as e:
    print("Silver : introuvable ->", str(e)[:150])

print("\n========== GOLD ==========")
for t in ["gold_popular_products", "gold_recommendations", "gold_association_rules"]:
    try:
        n = spark.read.format("hudi").load(f"{GOLD_BASE}/{t}").count()
        print(f"{t} : {n} lignes -> {verdict(n)}")
    except Exception as e:
        print(t, ": introuvable ->", str(e)[:150])