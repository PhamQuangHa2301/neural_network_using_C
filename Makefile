.DEFAULT_GOAL := build
.DELETE_ON_ERROR:

BUILD_DIR := build
LIBRARY := $(BUILD_DIR)/libmlp.a
SOURCES := $(wildcard src/*.c)
OBJECTS := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(SOURCES))
HEADERS := $(wildcard include/*.h)

.PHONY: all build example run clean

all: build

build: $(LIBRARY)

$(LIBRARY): $(OBJECTS) src Makefile
	$(RM) $@
	$(AR) rcs $@ $(OBJECTS)

$(BUILD_DIR)/%.o: src/%.c $(HEADERS) Makefile
	mkdir -p $(@D)
	$(CC) $(CPPFLAGS) -Iinclude $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/examples/%: examples/%.c $(LIBRARY) $(HEADERS) Makefile
	mkdir -p $(@D)
	$(CC) $(CPPFLAGS) -Iinclude $(CFLAGS) $(LDFLAGS) $< $(LIBRARY) $(LDLIBS) -lm -o $@

ifneq ($(filter example,$(MAKECMDGOALS)),)
EXAMPLE_FILE := $(filter %.c,$(MAKECMDGOALS))
ifneq ($(words $(EXAMPLE_FILE)),1)
$(error Usage: make example <file.c>)
endif
ifeq ($(wildcard examples/$(EXAMPLE_FILE)),)
$(error Example not found: examples/$(EXAMPLE_FILE))
endif

.PHONY: $(EXAMPLE_FILE)
$(EXAMPLE_FILE): example

example: $(BUILD_DIR)/examples/$(basename $(EXAMPLE_FILE))
	./$<
endif

run: $(BUILD_DIR)/examples/xor
	./$<

clean:
	$(RM) -r $(BUILD_DIR)
