#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep  9 22:48:19 2020

@author: letixa
"""
#--------------------------- COMO PEGAR UM TXT E TRANSFORMAR EM UMA LISTA ----------------------------------- #

import numpy as np

climate_year = []
climate_temperatura = []
f = open("/home/letixa/Desktop/LetixaDrive/IC_Leticia/Cursos /Introduction to bayesian/Climate_change/global_temperature_NASA_scaled_time_start_1900 (1).txt", "r")
for x in f:
    climate_year.append(x.split()[0])
    climate_temperatura.append(x.split()[1])
    
climate_temperatura[0] = 0  
climate_temperatura = list(map(float,climate_temperatura))

print(climate_temperatura)
climate_year.remove('Year') 
climate_year = list(map(int,climate_year))
print(climate_year)

co2 = []
ozone = []
f = open("/home/letixa/Desktop/LetixaDrive/IC_Leticia/Cursos /Introduction to bayesian/Climate_change/co2_ozone_data.txt", "r")
for x in f:
    co2.append(x.split()[1])
    ozone.append(x.split()[2])

co2.remove('co2') 
co2 = list(map(float,co2))
print(co2)

ozone.remove('ozone_depleting_substances') 
ozone = list(map(float,ozone))
print(ozone)

climate = np.array([13.9, 13.84, 13.7, 13.61, 13.5, 13.71, 13.77, 13.6, 13.56, 13.52, 13.56, 13.57, 13.64, 13.65, 13.84, 13.88, 13.67, 13.56, 13.72, 13.73, 13.74, 13.82, 13.73, 13.75, 13.74, 13.79, 13.91, 13.8, 13.81, 13.65, 13.85, 13.9, 13.83, 13.7, 13.86, 13.79, 13.84, 13.96, 13.97, 13.97, 14.11, 14.18, 14.05, 14.07, 14.2, 14.08, 13.93, 13.96, 13.89, 13.89, 13.82, 13.93, 14.01, 14.07, 13.85, 13.85, 13.79, 14.05, 14.08, 14.03, 13.98, 14.06, 14.05, 14.07, 13.8, 13.89, 13.95, 13.98, 13.93, 14.07, 14.03, 13.91, 14.01, 14.15, 13.92, 13.99, 13.9, 14.17, 14.07, 14.16, 14.27, 14.33, 14.13, 14.31, 14.16, 14.11, 14.18, 14.33, 14.4, 14.29, 14.44, 14.41, 14.21, 14.23, 14.31, 14.44, 14.33, 14.47, 14.62, 14.39, 14.4, 14.53, 14.62, 14.61, 14.54, 14.66, 14.61, 14.63, 14.51, 14.63, 14.69, 14.57, 14.61, 14.64, 14.73, 14.86, 14.98, 14.89, 14.82, 14.96])
print(climate[1] - climate[0])

mu_1 = mu_0 + slope * time
slope*time = mu_1 - mu_0
current_slope = climate[0]

    