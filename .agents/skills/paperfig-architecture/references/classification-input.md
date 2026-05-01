# Classification Input Standard

The standard classification input supports `predictions.csv` and `predictions.parquet`.

Both file formats must follow the same field specification. Do not create format-specific field names, meanings, or required columns.

After reading either file format, immediately convert the input into a `pandas.DataFrame`.

All downstream classification visualization modules must depend only on the `pandas.DataFrame` representation. They must not care whether the original file was CSV or Parquet.

Keep file-format handling at the classification IO boundary when that boundary is introduced.
