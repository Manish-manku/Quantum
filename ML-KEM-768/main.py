"""ML-KEM-768 (standardized Kyber, FIPS 203) key encapsulation practical.

ML-KEM is a post-quantum cryptographic algorithm: it runs on ordinary computers
and is designed to resist attacks from known quantum computers. It is NOT a
quantum algorithm.
"""

import hashlib
import hmac
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# Standard ML-KEM-768 sizes in bytes (FIPS 203)
EXPECTED_SIZES = {"public key": 1184, "private key": 2400, "ciphertext": 1088, "shared secret": 32}


def banner(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def preview(data, length=8):
    """Short hexadecimal preview; never the full value."""
    return data[:length].hex() + "..."


def load_backend():
    """Return (name, keygen, encaps, decaps) using a maintained ML-KEM-768 library."""
    try:
        import pqcrypto.kem.ml_kem_768 as kem

        def keygen():
            public_key, private_key = kem.generate_keypair()
            return public_key, private_key

        def encaps(public_key):
            ciphertext, shared_secret = kem.encrypt(public_key)
            return ciphertext, shared_secret

        def decaps(private_key, ciphertext):
            return kem.decrypt(private_key, ciphertext)

        return "pqcrypto (PQClean ML-KEM-768)", keygen, encaps, decaps
    except ImportError:
        pass

    try:
        from kyber_py.ml_kem import ML_KEM_768

        def keygen():
            public_key, private_key = ML_KEM_768.keygen()
            return public_key, private_key

        def encaps(public_key):
            shared_secret, ciphertext = ML_KEM_768.encaps(public_key)
            return ciphertext, shared_secret

        def decaps(private_key, ciphertext):
            return ML_KEM_768.decaps(private_key, ciphertext)

        return "kyber-py (ML-KEM-768)", keygen, encaps, decaps
    except ImportError:
        pass

    print("\n[ERROR] No ML-KEM-768 library was found.")
    print("Install it with:  python -m pip install -r requirements.txt")
    print("or simply run:    run.bat")
    sys.exit(1)


def tamper(data):
    """Flip one bit in the middle of the data."""
    modified = bytearray(data)
    modified[len(modified) // 2] ^= 0x01
    return bytes(modified)


def main():
    name, keygen, encaps, decaps = load_backend()
    print(f"Library in use: {name}")

    banner("STEP 1: Alice generates an ML-KEM-768 key pair")
    public_key, private_key = keygen()
    print(f"Public key size  : {len(public_key)} bytes | preview: {preview(public_key)}")
    print(f"Private key size : {len(private_key)} bytes | (never shown)")
    print("Alice keeps the private key secret and sends the public key to Bob.")

    banner("STEP 2: Bob encapsulates a shared secret with Alice's public key")
    ciphertext, bob_secret = encaps(public_key)
    print(f"Ciphertext size    : {len(ciphertext)} bytes | preview: {preview(ciphertext)}")
    print(f"Shared secret size : {len(bob_secret)} bytes | preview: {preview(bob_secret)}")
    print("Bob keeps his shared secret and sends only the ciphertext to Alice.")

    banner("STEP 3: Alice decapsulates the ciphertext with her private key")
    alice_secret = decaps(private_key, ciphertext)
    print(f"Alice's shared secret preview: {preview(alice_secret)}")

    banner("STEP 4: Verify that both parties hold the same shared secret")
    match = hmac.compare_digest(alice_secret, bob_secret)
    print(f"Secrets match: {match}")
    print("Key exchange result: " + ("SUCCESS" if match else "FAILED"))

    banner("STEP 5: Use the shared secret (HMAC-SHA256 message authentication)")
    message = b"Meet at the lab at 10:00."
    bob_tag = hmac.new(bob_secret, message, hashlib.sha256).digest()
    alice_check = hmac.new(alice_secret, message, hashlib.sha256).digest()
    verified = hmac.compare_digest(bob_tag, alice_check)
    print(f"Bob sends the message with tag {preview(bob_tag)}")
    print(f"Alice verifies the tag with her secret: {'VALID' if verified else 'INVALID'}")

    banner("STEP 6: Tamper with the ciphertext (attacker modifies one bit)")
    try:
        tampered_secret = decaps(private_key, tamper(ciphertext))
        different = not hmac.compare_digest(tampered_secret, bob_secret)
        print(f"Secret from tampered ciphertext: {preview(tampered_secret)}")
        print("ML-KEM uses implicit rejection: decapsulation does not raise an error,")
        print("it returns a different, unpredictable secret instead.")
        print(f"Different from Bob's secret: {different}")
        print("Tamper test: " + ("PASSED - tampering detected." if different else "FAILED"))
    except Exception as error:
        different = True
        print(f"Decapsulation rejected the tampered ciphertext: {error}")
        print("Tamper test: PASSED - tampering detected.")

    banner("STEP 7: Size check against the ML-KEM-768 standard (FIPS 203)")
    actual = {"public key": len(public_key), "private key": len(private_key),
              "ciphertext": len(ciphertext), "shared secret": len(bob_secret)}
    sizes_ok = True
    print(f"{'Item':<15}{'Expected':>10}{'Actual':>10}")
    for item, expected in EXPECTED_SIZES.items():
        status = "OK" if actual[item] == expected else "MISMATCH"
        sizes_ok = sizes_ok and actual[item] == expected
        print(f"{item:<15}{expected:>10}{actual[item]:>10}  {status}")

    if match and verified and different and sizes_ok:
        print("\nPractical completed successfully.")
    else:
        print("\n[ERROR] One or more checks failed.")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as error:
        print(f"\n[ERROR] The practical stopped unexpectedly: {error}")
        sys.exit(1)
