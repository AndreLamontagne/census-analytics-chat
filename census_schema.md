# Census schema (census://schema)

Two Kafka topics hold one census each: **census.canada** (292 Canadian census divisions) and
**census.usa** (600 US counties). Both use exactly the 15 columns below, in this order.
The files are synthetic practice data: province, state and code formats are real, but every
area is called "Synthetic area <code>" and every number was generated. Never quote them as
facts about Canada or the USA.

**country** (text): "Canada" or "USA". It tells which census a row comes from. With
topic="both" it is the column that colours the charts.

**region** (text): the province or territory (Canada, 13 values) or the state, including
the District of Columbia (USA, 51 values). Used by group_by="region".

**area_code** (text): the identifier of the area. Canada: the 4-digit Statistics Canada
census division code (the first 2 digits are the province). USA: the 5-digit county FIPS
code (2 digits for the state, 3 for the county). It is text, not a number, so the leading
zeros of US codes are kept. It is also the Kafka message key.

**area_name** (text): the name of the census division or county. In these practice files
it is always "Synthetic area <code>".

**population** (integer, persons): total population counted in the area. Canada: 2021
Census of Population count on May 11, 2021. USA: ACS 2017-2021 5-year estimate (an
average over five years from a sample survey, not a full count).

**land_area_km2** (number, km²): land area, water excluded. The US Census Bureau publishes
square miles; it is converted to km² (1 sq mi = 2.58999 km²).

**pop_density** (number, persons per km²): population divided by land area. Very
skewed: a few urban areas are hundreds of times denser than rural ones.

**median_age** (number, years): the age that divides the population into two halves of
equal size.

**pct_age_65_plus** (number, % of the population): share of people aged 65 years and over.
Same definition in both censuses.

**median_household_income** (number, local currency): median total income of households
in the reference year, before tax. Canada: in Canadian dollars (CAD), for the year 2020
(the 2021 Census asks about the previous calendar year, which includes pandemic benefits).
USA: in US dollars (USD), in 2021 inflation-adjusted dollars, averaged over 2017-2021.
Do not compare this column across countries: use median_household_income_usd instead.
A few cells are empty on purpose.

**median_household_income_usd** (number, USD): the same income converted to US dollars.
Canada: CAD × 0.7454 (one yearly exchange rate, see the report). USA: equal to
median_household_income. Use this column for any comparison between the two countries.
A yearly rate is only an approximation: it ignores the rate's movement during the year and
the difference in prices between the countries (purchasing power).

**pct_bachelor_or_higher** (number, % of adults): share of adults with a bachelor's degree
or higher. Canada: population aged 25 to 64 (Census Profile). USA: population aged 25 and
over (ACS table S1501), so older people, who less often have a degree, are included in the
US value. This age difference makes a direct comparison slightly unfair.

**unemployment_rate** (number, % of the labour force): unemployed persons divided by the
labour force (employed + unemployed looking for work). Canada: the census reference week of
May 2021, during the pandemic, aged 15 and over. USA: averaged over 2017-2021, aged 16 and
over. A few cells are empty on purpose.

**avg_household_size** (number, persons per household): population in private households
divided by the number of private households.

**pct_foreign_born** (number, % of the population): share of people born outside the
country. Canada: immigrants plus non-permanent residents ("born outside Canada"). USA:
"foreign born" (not a US citizen at birth). Density, age and this share move together in
the data: denser areas are younger and have more people born abroad.

## Which tool to use

- compare, average, top, which region -> query_census
- predict, explain, relationship, depends on, effect of -> run_linear_regression
- group, cluster, segment, similar, types of regions -> run_kmeans
- which topics / how many rows -> list_topics
- a question about what a column means -> no tool, answer from this file
