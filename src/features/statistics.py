"""Reproducible statistics for discrete MovieLens ratings."""


def rating_std_expression(
    window: str | None = None,
) -> str:
    """Return an exact-moment population standard deviation expression.

    Supports ordinary aggregation, named windows, and inline
    window specifications.

    Assumes validated ratings in increments of 0.5.
    """

    if window is None:
        over = ""
    elif window.strip().isidentifier():
        over = f" OVER {window.strip()}"
    else:
        over = f" OVER ({window})"

    scaled = "CAST(rating * 2 AS BIGINT)"

    count = f"COUNT(rating){over}"

    total = f"SUM({scaled}){over}"

    squared_total = f"SUM(({scaled}) * ({scaled})){over}"

    numerator = f"({count} * {squared_total} - {total} * {total})"

    return f"""
        CASE
            WHEN {count} = 0 THEN NULL
            ELSE
                SQRT(CAST({numerator} AS DOUBLE))
                / (2.0 * {count})
        END
    """
