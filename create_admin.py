from getpass import getpass
from src.auth_service import AuthService


def main():

    print("BookAI Studio - Admin Setup")
    print("-" * 35)

    username = input("Username: ").strip()
    name = input("Display name: ").strip()

    password = getpass("Password: ")
    confirmation = getpass("Confirm password: ")

    if password != confirmation:
        print("Passwords do not match.")
        raise SystemExit(1)

    auth = AuthService()

    try:
        user = auth.bootstrap_admin(
            username, name, password
        )

    except ValueError as exc:
        print("Account creation failed:", exc)
        raise SystemExit(1)

    print("\nADMIN ACCOUNT CREATED")
    print("ID:", user["id"])
    print("Username:", user["username"])
    print("Name:", user["display_name"])
    print("Role:", user["role"])


if __name__ == "__main__":
    main()
