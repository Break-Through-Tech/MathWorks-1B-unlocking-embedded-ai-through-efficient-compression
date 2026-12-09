/* STM32F303RE firmware used in the emulator: startup code, USART2 output, and a loop that
 * classifies every test window.
 *
 * The test windows are far too big for the chip, so the emulator provides them in an extra
 * memory region at 0x90000000 that does NOT exist on the real board. Each window is copied into
 * SRAM before processing, as readings from a sensor would be. */
#include <stdint.h>
#include "inference.h"

#define REG(addr)      (*(volatile uint32_t *)(addr))
#define USART2_CR1     REG(0x40004400)
#define USART2_BRR     REG(0x4000440C)
#define USART2_ISR     REG(0x4000441C)
#define USART2_TDR     REG(0x40004428)
#define SCB_CPACR      REG(0xE000ED88)

#define TEST_COUNT     (*(const volatile uint32_t *)0x90000000)
#define TEST_WINDOWS   ((const float *)0x90000004)
#define STACK_PAINT    0xDEADBEEFu

extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss, _estack;

static float work[2 * WINDOW];          /* the one large buffer: 32 KB */

static void put_char(char c)
{
    while (!(USART2_ISR & (1u << 7))) { }       /* wait until the transmit register is empty */
    USART2_TDR = (uint32_t)c;
}

static void put_text(const char *s) { while (*s) put_char(*s++); }

static void put_number(uint32_t v)
{
    char digits[10];
    int n = 0;
    do { digits[n++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (n) put_char(digits[--n]);
}

static uint32_t stack_bytes_used(void)
{
    const uint32_t *p = &_ebss;
    while (p < &_estack && *p == STACK_PAINT) p++;
    return (uint32_t)((const char *)&_estack - (const char *)p);
}

int main(void)
{
    USART2_BRR = 625;                           /* 115200 baud from 72 MHz */
    USART2_CR1 = (1u << 3) | (1u << 0);         /* transmitter and USART enable */

    float features[FEATURES];
    for (uint32_t n = 0; n < TEST_COUNT; n++) {
        const float *samples = TEST_WINDOWS + n * WINDOW;
        for (int i = 0; i < WINDOW; i++) work[2 * i] = samples[i];
        envelope_features(work, features);
        put_text("pred ");
        put_number((uint32_t)classify(features));
        put_text("\n");
    }
    put_text("stack ");
    put_number(stack_bytes_used());
    put_text("\ndone\n");
    for (;;) { }
}

void Reset_Handler(void)
{
    SCB_CPACR |= 0xFu << 20;                    /* switch the FPU on */
    __asm volatile ("dsb\n isb");

    for (uint32_t *src = &_sidata, *dst = &_sdata; dst < &_edata; ) *dst++ = *src++;
    for (uint32_t *dst = &_sbss; dst < &_ebss; ) *dst++ = 0;

    register uint32_t *sp __asm("sp");
    for (uint32_t *p = &_ebss; p < sp - 16; p++) *p = STACK_PAINT;   /* to measure stack use */

    main();
    for (;;) { }
}

static void Fault_Handler(void)
{
    put_text("FAULT\n");
    for (;;) { }
}

__attribute__((section(".isr_vector"), used))
static const void *vectors[] = {
    &_estack, (void *)Reset_Handler,
    (void *)Fault_Handler, (void *)Fault_Handler, (void *)Fault_Handler,
    (void *)Fault_Handler, (void *)Fault_Handler,
};
