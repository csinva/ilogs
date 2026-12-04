# MongoDB sample data benchmark inputs

The [MongoDB sample data](https://www.mongodb.com/docs/manual/sample-data/) (9 databases, 23 collections, 425,367 documents) as one JSONL file per collection, in mongoexport's default format (relaxed Extended JSON v2, compact separators, UTF-8).

## Source and terms
- Archive: `https://atlas-education.s3.amazonaws.com/sampledata.archive` (a `mongodump --archive` file, 398,249,219 bytes, Last-Modified 2026-06-24, downloaded 2026-12-04). The docs load it with `mongorestore --archive=sampledata.archive`; `convert.py` parses it directly, so no MongoDB server is needed.
- The docs state no licence for the sample data. Some databases name upstream sources: `sample_airbnb` is a random subset of [Inside Airbnb](http://insideairbnb.com/get-the-data.html), and `sample_training` draws on Crunchbase, NYC OpenData (inspections), OpenFlights (routes) and Citibike (trips). Use it for benchmarking only and check the upstream terms before redistributing it.

## Files
- `convert.py`: downloads the archive (if missing) to `/data20/chandan.singh/data/mongodb_sample/`, writes `collections/<db>.<collection>.jsonl` there (470 MB), `stats.json` (here and there: documents, BSON bytes, JSONL bytes per collection) and the benchmark sample.
- Benchmark sample, `data/sample_texts/mongodb_<db>_<collection>.jsonl`: the first whole documents, up to 100,000 bytes, of the main collection of 8 databases (790,335 bytes in total): airbnb listingsAndReviews, analytics transactions, geospatial shipwrecks, mflix movies, restaurants restaurants, supplies sales, training inspections, weatherdata data. `sample_guides` (8 planets, 1.5 KB) is left out.
- Set ids (`data/benchmarks/datasets.py`): `mongodb-10k` (8 inputs of 10 KB, the report 01 cut), `mongodb-full` (the 8 sample files), `mongodb_all-<cut>` / `mongodb_all-full` (all 23 collection files on `/data20`).

## Checks
- Re-encoding each JSON line to BSON reproduces the archive bytes for 425,284 of 425,367 documents. The other 83 (`sample_training.routes`) hold a NaN that reads back as a NaN with a different bit pattern.
- Classical ratios on `mongodb-10k` (total input bytes / total compressed bytes of the 8 inputs, each compressed separately): gzip -9 4.36, xz -9e 4.64, zstd -19 4.62 (Loghub 8.0 to 9.0, PairLogs 3.4, SWE-chat 2.5 to 2.6 for comparison).
