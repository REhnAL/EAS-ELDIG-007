#ifndef LCD_I2C_H
#define LCD_I2C_H

#include "stm32f1xx_hal.h"

extern volatile uint8_t lcd_ready;
extern volatile uint8_t lcd_address;

void LCD_Init(I2C_HandleTypeDef *hi2c);

void LCD_Update(
    float distance,
    uint16_t adc,
    uint8_t U,
    uint8_t H,
    uint8_t L,
    uint8_t Q,
    uint8_t buzzer
);

#endif
