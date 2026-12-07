# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 09:57:16 2026

@author: Admin
"""

#pip install bs4
from bs4 import BeautifulSoup
soup=BeautifulSoup(open("sample_doc.html"),'html.parser')
print(soup)
#it is going to show all the html contents extracted
soup.text
#it is going to show all the html contents extracted
soup.find('address')
soup.find_all('address')
soup.find_all('q')
soup.find_all('b')
table=soup.find('table')
table
for row in table.find_all('tr'):
    columns=row.find_all('td')
    print(columns)
    #it will show all the rows except first row
    #Now we want ti disply M.Tech which is located in the third row and second column
    #i nedd to give [3][2]
    table.find_all('tr')[3].find_all('td')[2]
    table.find_all('tr')[3].find_all('td')[0]    
    
