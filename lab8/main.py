import warnings
import pandas as pd
import matplotlib.pyplot as plt
import data_parser as dp
import efficiency as ef
import lsq_model as lm

warnings.filterwarnings('ignore')
pd.set_option('display.width', 220)

regions, countries = dp.parse('data/Data_Set_1.xlsx')
dp.preliminary(regions, countries)

table = ef.regional(regions)
groups = ef.pareto(countries)
matrix = ef.portfolio(countries)

d, res, C = lm.fit(countries)
lm.plot(d, res)
fc = lm.forecast(countries, C)

with pd.ExcelWriter('results.xlsx') as w:
    table.round(3).to_excel(w, sheet_name='регіони')
    countries.assign(група=groups).to_excel(w, sheet_name='країни')
    fc.round(0).to_excel(w, sheet_name='прогноз 2021')
print("\nрезультати збережено у файл results.xlsx")
plt.show()
