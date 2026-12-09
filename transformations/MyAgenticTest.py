import dlt
from pyspark.sql import functions as F

# Test second commit + push

# 1. Customer Dimension (dim_customers) with median geolocation
@dlt.table(name="dim_customers")
def dim_customers():
    customers = spark.read.table("workspace.default.olist_customers_dataset")
    geo = (
        spark.read.table("workspace.default.olist_geolocation_dataset")
            .groupby("geolocation_zip_code_prefix")
            .agg(
                F.expr("percentile_approx(geolocation_lat, 0.5)").alias("median_latitude"),
                F.expr("percentile_approx(geolocation_lng, 0.5)").alias("median_longitude"),
                F.first("geolocation_city").alias("geolocation_city"),
                F.first("geolocation_state").alias("geolocation_state")
            )
    )
    return (
        customers.join(
            geo, customers.customer_zip_code_prefix == geo.geolocation_zip_code_prefix, "left"
        )
        .select(
            "customer_id", "customer_unique_id", "customer_zip_code_prefix",
            "customer_city", "customer_state",
            "median_latitude", "median_longitude", "geolocation_city", "geolocation_state"
        )
    )

# 2. Product Dimension (dim_products) with category translation
@dlt.table(name="dim_products")
def dim_products():
    products = spark.read.table("workspace.default.olist_products_dataset")
    translation = spark.read.table("workspace.default.product_category_name_translation")
    joined = products.join(
        translation,
        products.product_category_name == translation.product_category_name,
        "left"
    )
    return (
        joined.select(
            products.product_id,
            F.initcap(F.regexp_replace(products.product_category_name, "_", " ")).alias("product_category_name"),
            F.initcap(F.regexp_replace(translation.product_category_name_english, "_", " ")).alias("product_category_name_english"),
            products.product_name_lenght,
            products.product_description_lenght,
            products.product_photos_qty,
            products.product_weight_g,
            products.product_length_cm,
            products.product_height_cm,
            products.product_width_cm
        ).distinct()
    )

# 3. Seller Dimension (dim_sellers) with median geolocation
@dlt.table(name="dim_sellers")
def dim_sellers():
    sellers = spark.read.table("workspace.default.olist_sellers_dataset")
    geo = (
        spark.read.table("workspace.default.olist_geolocation_dataset")
            .groupby("geolocation_zip_code_prefix")
            .agg(
                F.expr("percentile_approx(geolocation_lat, 0.5)").alias("median_latitude"),
                F.expr("percentile_approx(geolocation_lng, 0.5)").alias("median_longitude"),
                F.first("geolocation_city").alias("geolocation_city"),
                F.first("geolocation_state").alias("geolocation_state")
            )
    )
    return (
        sellers.join(
            geo, sellers.seller_zip_code_prefix == geo.geolocation_zip_code_prefix, "left"
        )
        .select(
            "seller_id", "seller_zip_code_prefix", "seller_city", "seller_state",
            "median_latitude", "median_longitude", "geolocation_city", "geolocation_state"
        )
    )

# 4. Fact Table (fact_orders) — integrates review (average) and all keys, NO payments
@dlt.table(name="fact_orders")
def fact_orders():
    orders = spark.read.table("workspace.default.olist_orders_dataset")
    items = spark.read.table("workspace.default.olist_order_items_dataset")
    reviews = spark.read.table("workspace.default.olist_order_reviews_dataset")
    joined = (items.join(orders, items.order_id == orders.order_id)
                  .join(reviews, items.order_id == reviews.order_id, how="left"))
    return (joined
            .groupby(
                items.order_id, orders.customer_id, items.product_id, items.seller_id,
                orders.order_status, orders.order_purchase_timestamp, orders.order_approved_at,
                orders.order_delivered_carrier_date, orders.order_delivered_customer_date,
                orders.order_estimated_delivery_date, items.order_item_id, items.price,
                items.freight_value, items.shipping_limit_date
            )
            .agg(F.avg(reviews.review_score).alias("avg_review_score"))
            .select(
                items.order_id, orders.customer_id, items.product_id, items.seller_id,
                orders.order_status, orders.order_purchase_timestamp, orders.order_approved_at,
                orders.order_delivered_carrier_date, orders.order_delivered_customer_date,
                orders.order_estimated_delivery_date, items.order_item_id, items.price,
                items.freight_value, items.shipping_limit_date, "avg_review_score"
            ))

# 5. Payment Fact Table (fact_payments) — One row per payment event
@dlt.table(name="fact_payments")
def fact_payments():
    payments = spark.read.table("workspace.default.olist_order_payments_dataset")
    return payments.select(
        "order_id","payment_sequential","payment_type","payment_installments","payment_value"
    )
