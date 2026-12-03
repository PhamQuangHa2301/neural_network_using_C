.DEFAULT_GOAL := all
.DELETE_ON_ERROR:

BUILD_DIR := build
LIBRARY := $(BUILD_DIR)/libmlp.a
SOURCES := $(wildcard src/*.c)
OBJECTS := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(SOURCES))
HEADERS := $(wildcard include/*.h)
EXAMPLES := $(patsubst examples/%.c,$(BUILD_DIR)/examples/%,$(wildcard examples/*.c))

.PHONY: all build example run clean

all: run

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
EXAMPLE_ARG := $(filter-out example,$(MAKECMDGOALS))
ifeq ($(strip $(EXAMPLE_ARG)),)
example:
	@printf '%s\n' 'Available examples:' $(notdir $(wildcard examples/*.c))
	@echo "Usage: make example <name>"
else
ifneq ($(words $(EXAMPLE_ARG)),1)
$(error Usage: make example <name>)
endif
EXAMPLE_NAME := $(patsubst %.c,%,$(EXAMPLE_ARG))
ifeq ($(filter $(EXAMPLE_NAME),$(basename $(notdir $(wildcard examples/*.c)))),)
$(error Example not found: $(EXAMPLE_ARG). Run 'make example' to list available examples)
endif

.PHONY: $(EXAMPLE_ARG)
$(EXAMPLE_ARG): example
	@:

example: $(BUILD_DIR)/examples/$(EXAMPLE_NAME)
	./$<
endif
endif

run: $(EXAMPLES)
	@set -e; for example in $(EXAMPLES); do \
		echo "Running $$example"; \
		./$$example; \
	done

clean:
	$(RM) -r $(BUILD_DIR)
