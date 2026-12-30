# nlohmann/json is header-only. Prefer an explicit location, then the checked-in
# submodule, package metadata, Homebrew, and finally the compiler's search path.
# JSON_INCLUDE_DIR names the directory containing nlohmann/json.hpp.
JSON_INCLUDE_DIR ?=
JSON_CXXFLAGS :=

ifneq ($(strip $(JSON_INCLUDE_DIR)),)
JSON_CXXFLAGS := -I"$(JSON_INCLUDE_DIR)"
else ifneq ($(wildcard json/single_include/nlohmann/json.hpp),)
JSON_CXXFLAGS := -I./json/single_include
else
JSON_CXXFLAGS := $(shell command -v pkg-config >/dev/null 2>&1 && pkg-config --cflags nlohmann_json 2>/dev/null)
ifeq ($(strip $(JSON_CXXFLAGS)),)
JSON_BREW_PREFIX := $(shell command -v brew >/dev/null 2>&1 && brew --prefix nlohmann-json 2>/dev/null)
ifneq ($(strip $(JSON_BREW_PREFIX)),)
JSON_CXXFLAGS := -I"$(JSON_BREW_PREFIX)/include"
endif
endif
endif
