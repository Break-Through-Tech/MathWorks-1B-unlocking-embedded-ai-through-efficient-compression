/* Test firmware: classify each spectrogram, print results and peak stack over USART2. */
#include <stdint.h>
#include "cnn.h"

#define REG(address) (*(volatile uint32_t *)(address))
#define CPACR      REG(0xE000ED88u) /* enables the FPU */
#define USART2_CR1 REG(0x40004400u)
#define USART2_ISR REG(0x4000441Cu)
#define USART2_TDR REG(0x40004428u)

#define STACK_PATTERN 0xA5A5A5A5u

/* Exists only in the emulator. */
struct test_data {
    uint32_t count;
    float inputs[];
};
#define TEST_DATA ((const struct test_data *)0x90000000u)

extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss, _estack;

static void put_char(char c)
{
    while (!(USART2_ISR & (1u << 7)))
        ;
    USART2_TDR = (uint32_t)c;
}

static void put_text(const char *s)
{
    while (*s)
        put_char(*s++);
}

static void put_number(uint32_t value)
{
    char digits[10];
    int n = 0;
    do {
        digits[n++] = (char)('0' + value % 10u);
        value /= 10u;
    } while (value);
    while (n)
        put_char(digits[--n]);
}

/* The first overwritten word marks the deepest the stack went. */
static uint32_t peak_stack_bytes(void)
{
    const volatile uint32_t *p = &_ebss;
    while (p < &_estack && *p == STACK_PATTERN)
        p++;
    return (uint32_t)((const uint8_t *)&_estack - (const uint8_t *)p);
}

__attribute__((noinline)) static void run(void)
{
    USART2_CR1 = (1u << 3) | (1u << 0); /* TE, UE */

    for (uint32_t i = 0; i < TEST_DATA->count; i++) {
        uint8_t scores[CNN_CLASSES];
        int pred = cnn_predict(TEST_DATA->inputs + i * CNN_INPUT_VALUES, scores, 0, 0);

        put_text("pred ");
        put_number((uint32_t)pred);
        put_text(" scores");
        for (int c = 0; c < CNN_CLASSES; c++) {
            put_char(' ');
            put_number(scores[c]);
        }
        put_char('\n');
    }
    put_text("stack ");
    put_number(peak_stack_bytes());
    put_text("\ndone\n");
}

void Reset_Handler(void)
{
    CPACR |= 0xFu << 20;
    __asm volatile("dsb\n isb");

    const uint32_t *src = &_sidata;
    for (uint32_t *dst = &_sdata; dst < &_edata;)
        *dst++ = *src++;
    for (uint32_t *dst = &_sbss; dst < &_ebss;)
        *dst++ = 0;

    /* Fill free RAM to measure stack use. */
    uint32_t *sp;
    __asm volatile("mov %0, sp" : "=r"(sp));
    for (volatile uint32_t *p = &_ebss; p < sp; p++)
        *p = STACK_PATTERN;

    run();
    for (;;)
        ;
}

static void Fault_Handler(void)
{
    put_text("FAULT\n");
    for (;;)
        ;
}

/* Vector table. No interrupts are used. */
__attribute__((section(".isr_vector"), used))
static const uintptr_t vectors[] = {
    (uintptr_t)&_estack,
    (uintptr_t)Reset_Handler,
    (uintptr_t)Fault_Handler, /* NMI */
    (uintptr_t)Fault_Handler, /* HardFault */
    (uintptr_t)Fault_Handler, /* MemManage */
    (uintptr_t)Fault_Handler, /* BusFault */
    (uintptr_t)Fault_Handler, /* UsageFault */
};
