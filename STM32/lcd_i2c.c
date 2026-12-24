/*
 * lcd_i2c.c
 *
 *  Created on: Dec 23, 2026
 *      Author: Raihan
 */

#include "lcd_i2c.h"
#include <stdio.h>
#include <string.h>

#define LCD_BL 0x08
#define LCD_EN 0x04
#define LCD_RS 0x01

static I2C_HandleTypeDef *lcd_i2c;

volatile uint8_t lcd_ready = 0;
volatile uint8_t lcd_address = 0;

static uint32_t last_refresh = 0;
static uint32_t start_time = 0;

static char previous[2][17];

static uint8_t LCD_Send(uint8_t *data, uint16_t size)
{
    if (HAL_I2C_Master_Transmit(
        lcd_i2c,
        lcd_address << 1,
        data,
        size,
        25
    ) != HAL_OK)
    {
        lcd_ready = 0;
        return 0;
    }

    return 1;
}

static void LCD_Nibble(uint8_t value)
{
    uint8_t data = (value & 0xF0) | LCD_BL;

    uint8_t buffer[3] = {
        data,
        data | LCD_EN,
        data
    };

    LCD_Send(buffer, 3);
}

static void LCD_Encode(
    uint8_t value,
    uint8_t mode,
    uint8_t *buffer
)
{
    uint8_t high =
        (value & 0xF0) | LCD_BL | mode;

    uint8_t low =
        ((value << 4) & 0xF0) | LCD_BL | mode;

    buffer[0] = high;
    buffer[1] = high | LCD_EN;
    buffer[2] = high;

    buffer[3] = low;
    buffer[4] = low | LCD_EN;
    buffer[5] = low;
}

static void LCD_Command(uint8_t command)
{
    uint8_t buffer[6];

    LCD_Encode(command, 0, buffer);

    LCD_Send(buffer, sizeof(buffer));

    if (command == 0x01 || command == 0x02)
        HAL_Delay(2);
}

static void LCD_WriteLine(
    uint8_t row,
    const char *text
)
{
    if (!lcd_ready || row > 1)
        return;

    char line[17];

    snprintf(line, sizeof(line), "%-16.16s", text);

    // Jangan menulis ulang jika tidak ada perubahan
    if (strcmp(previous[row], line) == 0)
        return;

    uint8_t buffer[102];

    LCD_Encode(
        row == 0 ? 0x80 : 0xC0,
        0,
        buffer
    );

    for (uint8_t i = 0; i < 16; i++)
    {
        LCD_Encode(
            line[i],
            LCD_RS,
            &buffer[6 + i * 6]
        );
    }

    if (LCD_Send(buffer, sizeof(buffer)))
    {
        memcpy(previous[row], line, 17);
    }
}

void LCD_Init(I2C_HandleTypeDef *hi2c)
{
    lcd_i2c = hi2c;
    lcd_ready = 0;

    HAL_Delay(50);

    // Deteksi alamat I2C PCF8574 / PCF8574A
    const uint8_t addresses[] = {
        0x27, 0x3F,
        0x20, 0x21, 0x22, 0x23,
        0x24, 0x25, 0x26,
        0x38, 0x39, 0x3A, 0x3B,
        0x3C, 0x3D, 0x3E
    };

    for (uint8_t i = 0;
         i < sizeof(addresses);
         i++)
    {
        if (HAL_I2C_IsDeviceReady(
            lcd_i2c,
            addresses[i] << 1,
            2,
            10
        ) == HAL_OK)
        {
            lcd_address = addresses[i];
            lcd_ready = 1;
            break;
        }
    }

    // Sistem utama tetap berjalan jika LCD gagal
    if (!lcd_ready)
        return;

    LCD_Nibble(0x30);
    HAL_Delay(5);

    LCD_Nibble(0x30);
    HAL_Delay(2);

    LCD_Nibble(0x30);
    HAL_Delay(2);

    LCD_Nibble(0x20);
    HAL_Delay(2);

    LCD_Command(0x28);
    LCD_Command(0x08);
    LCD_Command(0x01);
    LCD_Command(0x06);
    LCD_Command(0x0C);

    memset(previous, 0, sizeof(previous));

    LCD_WriteLine(0, "   FLOODGATE");
    LCD_WriteLine(1, "SYSTEM READY");

    start_time = HAL_GetTick();
}

void LCD_Update(
    float distance,
    uint16_t adc,
    uint8_t U,
    uint8_t H,
    uint8_t L,
    uint8_t Q,
    uint8_t buzzer
)
{
    if (!lcd_ready)
        return;

    uint32_t now = HAL_GetTick();

    // Splash screen selama 1,5 detik
    if (now - start_time < 1500)
        return;

    // Refresh maksimal setiap 250 ms
    if (now - last_refresh < 250)
        return;

    last_refresh = now;

    // Pergantian halaman setiap 3 detik
    uint8_t page =
        ((now - start_time - 1500) / 3000) % 3;

    char line1[32];
    char line2[32];

    switch (page)
    {
        case 0:

            snprintf(
                line1, sizeof(line1),
                "GATE: %s",
                Q ? "OPEN" : "CLOSED"
            );

            snprintf(
                line2, sizeof(line2),
                "U:%u H:%u L:%u Q:%u",
                U, H, L, Q
            );

            break;

        case 1:

            // Penanganan US100 timeout / invalid
            if (distance <= 2.0f)
            {
                snprintf(
                    line1, sizeof(line1),
                    "US100: INVALID"
                );
            }
            else
            {
                int d = (int)(distance * 100);

                snprintf(
                    line1, sizeof(line1),
                    "US100:%d.%02dcm",
                    d / 100,
                    d % 100
                );
            }

            snprintf(
                line2, sizeof(line2),
                "ADC:%u F:%s",
                adc,
                L ? "UP" : "DOWN"
            );

            break;

        case 2:

            snprintf(
                line1, sizeof(line1),
                "SERVO:%u LED:%s",
                Q ? 90 : 0,
                Q ? "ON" : "OFF"
            );

            snprintf(
                line2, sizeof(line2),
                "BUZZER: %s",
                buzzer ? "ON" : "OFF"
            );

            break;
    }

    LCD_WriteLine(0, line1);
    LCD_WriteLine(1, line2);
}
