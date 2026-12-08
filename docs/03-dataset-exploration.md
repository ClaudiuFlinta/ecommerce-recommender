# Chapter 3 --- Dataset Investigation and Exploratory Data Analysis

## 3.1 Purpose

This chapter investigates the RetailRocket dataset before implementation
of the recommendation model. The analysis covers file structure, data
quality, user and product activity, event types, product metadata, and
the time dimension. Findings are used to establish the initial
data-preparation and evaluation decisions.

The analysis was performed with Python 3.11 and pandas, NumPy,
Matplotlib, and Seaborn in the `ecommerce-recommender` environment.

## 3.2 Dataset source and files

The dataset was obtained from Kaggle:
https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset

The raw files stored in `data/raw/` are:

  File                          Contents
  ----------------------------- ----------------------------------------
  `events.csv`                  Visitor interaction events
  `item_properties_part1.csv`   Timestamped item properties
  `item_properties_part2.csv`   Additional timestamped item properties
  `category_tree.csv`           Category hierarchy

Initial dimensions:

  File                                  Rows   Columns
  ----------------------------- ------------ ---------
  `events.csv`                     2,756,101         5
  `item_properties_part1.csv`     10,999,999         4
  `item_properties_part2.csv`      9,275,903         4
  `category_tree.csv`                  1,669         2

`events.csv` contains `timestamp`, `visitorid`, `event`, `itemid`, and
`transactionid`. Both property files contain `timestamp`, `itemid`,
`property`, and `value`. The category tree contains `categoryid` and
`parentid`.

The original CSV files are preserved as raw source data. Cleaning is
performed on derived data rather than modifying the originals.

## 3.3 Initial data quality

The initial inspection found:

  Column                              Missing values
  --------------------------------- ----------------
  `events.csv`: `transactionid`            2,733,644
  `category_tree.csv`: `parentid`                 25
  Other inspected columns                          0

Missing transaction IDs are expected for many non-transaction events.
The 25 missing category parent IDs are root-category candidates, not
automatically data errors.

The `property` column was inferred as text in one property file and
numeric in the other. The analysis therefore converts it to text
(`astype(str)`) before filtering or combining property records.

## 3.4 Interaction types and scale

The event types are `view`, `addtocart`, and `transaction`. After exact
duplicate removal, counts were:

  Event            Interactions
  ------------- ---------------
  View                2,664,218
  Add to cart            68,966
  Transaction            22,457
  **Total**       **2,755,641**

![Interaction counts by event type](images/event_types.png)

The dataset contains 1,407,580 unique visitors and 235,061 unique
products with at least one interaction. Views dominate, while
add-to-cart and transaction events are less frequent but represent
stronger behavioral signals.

## 3.5 Duplicate event investigation

`events.duplicated().sum()` identified 460 duplicate occurrences beyond
the first copy. Using `keep=False` identified 918 rows that belong to
duplicate groups. The multiplicity check found 456 groups occurring
twice and 2 groups occurring three times: 458 duplicated groups in
total.

Rows belonging to duplicate groups:

  Event           Rows
  ------------- ------
  Add to cart      732
  View             186
  Transaction        0

The preparation rule is to remove exact duplicate event rows from
derived data while preserving the original raw file. Repeated events
with different timestamps or other differing fields are retained because
they may represent separate actions.

## 3.6 User activity

Activity was calculated as the number of event rows per visitor after
exact duplicate removal.

  Statistic              Interactions per user
  -------------------- -----------------------
  Mean                                    1.96
  Standard deviation                     12.58
  Minimum                                    1
  25th percentile                            1
  Median                                     1
  75th percentile                            2
  Maximum                                7,757

  User activity         Users   Approximate share
  --------------- ----------- -------------------
  1 interaction     1,001,591               71.2%
  2--5                347,362               24.7%
  6--10                39,060                2.8%
  More than 10         19,567                1.4%

![User activity groups](images/user_activity_groups.png)

The user interaction distribution is highly sparse: about 71.2% of
visitors have only one recorded interaction. This limits the behavioral
history available for personalized collaborative filtering. The mean is
higher than the median because a small number of visitors have very
large histories.

## 3.7 Product activity

  Statistic              Interactions per product
  -------------------- --------------------------
  Mean                                      11.72
  Standard deviation                        37.02
  Minimum                                       1
  25th percentile                               1
  Median                                        3
  75th percentile                               9
  Maximum                                   3,412

  Product activity     Products   Approximate share
  ------------------ ---------- -------------------
  1 interaction          73,616               31.3%
  2--5                   81,151               34.5%
  6--10                  29,238               12.4%
  More than 10           51,056               21.7%

![Product activity groups](images/product_activity_groups.png)

The median product has three interactions. The most interacted product
was item `187946` with 3,412 interactions, followed by item `461686`
with 2,975. These are dataset identifiers, not human-readable product
names.

## 3.8 Event types by product

After duplicate removal:

  Event              Events   Unique products
  ------------- ----------- -----------------
  View            2,664,218           234,838
  Add to cart        68,966            23,903
  Transaction        22,457            12,025

The most viewed product was `187946` with 3,410 views. The most
frequently added-to-cart and purchased product was `461686`, with 304
add-to-cart events and 133 transactions. This difference reinforces that
views, carts, and transactions should not be treated as identical
signals.

## 3.9 Category hierarchy

The category tree contains 1,669 rows and 1,669 unique category IDs.
There are 25 missing parent IDs, which are root-category candidates, and
362 distinct non-null parent IDs.

The tree supplies category relationships but not readable category
names. The project can use category IDs and their hierarchy, but must
not invent human-readable labels.

## 3.10 Timestamped item properties

The property files were processed in chunks of 500,000 rows to reduce
memory use. Two identifiable properties were investigated: `categoryid`
and `available`.

### 3.10.1 Category records and validation

There are 788,214 `categoryid` records covering 417,053 unique products,
with 1,242 distinct category values.

Comparison against the category tree:

  Validation                                Records
  ----------------------------------- -------------
  Category values found in the tree         788,047
  Values not found in the tree                  167
  **Total**                             **788,214**

Approximately 99.98% of category records match the supplied category
tree. The 167 unmatched records represent 30 distinct numeric category
IDs. The largest unmatched group is category `306`, appearing 91 times.

Unmatched values are retained rather than silently discarded or assigned
invented parent categories. A later hierarchy join may leave their
parent information missing.

### 3.10.2 Category coverage and history

Of the 235,061 products with interactions, 185,246 have at least one
category record and 49,815 do not. This is 78.81% existence-based
category coverage among interacted products. It does not guarantee that
the category was available at the time of each interaction.

Category values can change over time. For example, item `25` has
category `1509` in earlier records and category `72` in later records.
The dataset provides item IDs, not product titles, so this tells us that
the recorded category changed; it does not tell us the item's real-world
product name.

Correct aggregation of category history found:

  Statistic                                            Result
  ------------------------------------------------- ---------
  Products with category records                      417,053
  Mean category records per product                      1.89
  Median category records per product                       1
  Maximum category records for a product                   18
  Products with multiple distinct category values      23,352

  Distinct category values per product     Products
  -------------------------------------- ----------
  1                                         393,701
  2                                          21,373
  3                                           1,931
  4                                              48

A product/timestamp conflict check found 788,214 unique
product/timestamp combinations and zero combinations with multiple
distinct category values. Thus, no simultaneous conflicting category
values were found.

For time-aware use at time `t`, the intended rule is to select the
latest category record with timestamp less than or equal to `t`. If none
exists, category information is unavailable at that time.

### 3.10.3 Availability records

There are 1,503,639 `available` records covering 417,053 unique
products.

  Stored value     Records   Approximate share
  -------------- --------- -------------------
  `0`              863,086               57.4%
  `1`              640,553               42.6%

There are 67,001 products with multiple distinct availability values
over time. The product/timestamp consistency check found 1,503,639
unique combinations and zero conflicting combinations.

The values are stored as `0` and `1`. Their exact business meaning
should be confirmed from dataset documentation before labeling them
definitively as unavailable and available. They are timestamped, so
their value can vary over time. A time-aware lookup should use the
latest record at or before the relevant time, leaving the value unknown
if no earlier record exists.

## 3.11 Interaction timeline

Timestamps are Unix milliseconds. After conversion to datetime, the
observation period is:

-   First interaction: `2015-05-03 03:00:04.384`
-   Last interaction: `2015-09-18 02:59:47.788`

Monthly interaction counts after exact duplicate removal:

  Month               Interactions
  ---------------- ---------------
  May 2015                 590,584
  June 2015                610,313
  July 2015                697,849
  August 2015              553,237
  September 2015           303,658
  **Total**          **2,755,641**

![Monthly interactions](images/monthly_interactions.png)

July has the highest volume. September is a partial month because the
dataset ends on September 18. The first and last weekly intervals are
also partial weeks.

## 3.12 Implications for ALS and the LLM extension

The event log contains implicit behavioral feedback rather than explicit
ratings. For the first ALS experiment, the project adopts these initial
event weights:

  Event           Initial weight
  ------------- ----------------
  View                         1
  Add to cart                  3
  Transaction                  5

These are experimental design choices, not values supplied by the
dataset. They encode the assumption that adding an item to a cart is a
stronger positive signal than viewing it, and a transaction is stronger
still.

Weighted events will be aggregated by visitor and item to construct the
ALS input. The exact aggregation and confidence transformation will be
specified in the implementation chapter.

The user-item matrix will be sparse. Users with little or no history are
difficult to personalize for, so a fallback such as popular-item
recommendations may be needed.

Evaluation will use a chronological split: earlier interactions for
training and later interactions for testing. The exact cutoff will be
selected during data preparation. Random splitting is avoided because it
can allow future behavior to influence training.

The dataset does not include a conventional catalogue of readable
product titles and descriptions. The later LLM component must therefore
not invent product names, specifications, or category labels.
Explanations must be grounded in fields and behavioral evidence actually
available to the system.

## 3.13 Data preparation rules

The investigation establishes these initial rules:

1.  Preserve original CSV files in `data/raw/`.
2.  Remove exact duplicate event rows from derived interaction data.
3.  Retain repeated events that differ in timestamp or other recorded
    fields.
4.  Map events to initial weights: view = 1, add-to-cart = 3,
    transaction = 5.
5.  Aggregate weighted interactions by visitor and item for ALS.
6.  Use a chronological train/test split.
7.  Treat category and availability as timestamped properties.
8.  For time-aware metadata, select the latest record at or before the
    relevant timestamp.
9.  Preserve unmatched category IDs and missing metadata.
10. Do not invent product names or meanings for undocumented numeric
    properties.

## 3.14 Conclusion

RetailRocket contains 2,755,641 non-duplicate interactions, 1,407,580
visitors, and 235,061 interacted products. The interaction data is
highly sparse, particularly on the user side. Product metadata is
timestamped and can change over time.

The investigation identified exact duplicate event rows, characterized
user and product activity, validated most category records against the
category tree, and found no simultaneous conflicting category or
availability values for the same product and timestamp.

These findings support an implicit-feedback ALS model using weighted
interactions, chronological evaluation, and point-in-time handling of
metadata. The next implementation stage will construct the weighted
user-item data, train ALS, generate candidate recommendations, and
evaluate model performance.
