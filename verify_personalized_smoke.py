from src.recommendation_service import RecommendationService

from src.personalized_recommendation import (
    PersonalizedRecommendationService
)


def main():

    print("Loading trained recommendation models...")

    research = RecommendationService.from_reports("reports")

    service = PersonalizedRecommendationService(research)

    print("Research users:", len(research.users))
    print("Books:", len(research.books))
    print("Item factor shape:", research.Q.shape)

    profiles = [
        {},
        {1: 2, 2: 1},
        {1: 5},
        {1: 5, 2: 5, 4: 4},
        {1: 2, 2: 1, 4: 5, 5: 4, 7: 5}
    ]

    models = research.available_models()

    passed = 0

    for ratings in profiles:

        print("\nPROFILE:", ratings)

        for model in models:

            result = service.recommend(
                ratings=ratings,
                completed_book_ids=[3],
                model=model,
                k=10
            )

            ids = result["book_ids"]

            assert len(ids) == 10
            assert len(set(ids)) == 10
            assert not set(ids).intersection(ratings)
            assert 3 not in ids

            if not any(
                r >= 4 for r in ratings.values()
            ):
                assert result["effective_model"] == "popularity"

            print(
                model,
                "| Effective:", result["effective_model"],
                "| CF:", result["cf_weight"],
                "| ALS:", result["als_weight"],
                "| Latency:",
                round(result["latency_ms"], 3),
                "| Books:", ids
            )

            passed += 1

    print("\nVerified scenarios:", passed)

    print(
        "PERSONALIZED RECOMMENDATION SMOKE TEST PASSED"
    )


if __name__ == "__main__":
    main()