BINARY := reprospec
PKG := ./cmd/reprospec
VERSION := $(shell git describe --tags --always --dirty 2>/dev/null || echo "0.1.0-dev")
LDFLAGS := -X main.version=$(VERSION)

.PHONY: build vet test lint clean install

build:
	go build -ldflags "$(LDFLAGS)" -o $(BINARY) $(PKG)

vet:
	go vet ./...

test:
	go test ./...

install:
	go install -ldflags "$(LDFLAGS)" $(PKG)

clean:
	rm -f $(BINARY)